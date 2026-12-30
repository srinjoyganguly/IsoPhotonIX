// Integer cover for three layers. Every exclusion uses outward bounds.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <climits>
#ifdef NDEBUG
#error Keep arithmetic checks enabled
#endif
using namespace std;
using L=long long;
using W=__int128;
#ifndef BITS
#define BITS 36
#endif
constexpr L S=1LL<<BITS;
static_assert(BITS==36 || BITS==40);
L exact(W v){assert(v>=LLONG_MIN && v<=LLONG_MAX);return L(v);}
struct I { L a,b; I(L x=0):a(exact(W(x)*S)),b(a){} I(L l,L h):a(l),b(h){assert(l<=h);} };
I operator+(I x,I y){return {x.a+y.a,x.b+y.b};}
I operator-(I x,I y){return {x.a-y.b,x.b-y.a};}
I operator-(I x){return {-x.b,-x.a};}
I operator*(I x,I y){
    W a=W(x.a)*y.a,b=W(x.a)*y.b,c=W(x.b)*y.a,d=W(x.b)*y.b;
    return {exact(min({a,b,c,d})>>BITS),exact(-((-max({a,b,c,d}))>>BITS))};
}
I q(L x,L y){
    assert(y>0);
    if(x<0)return -q(-x,y);
    return {exact(W(x)*S/y),exact((W(x)*S+y-1)/y)};
}
I operator/(I x,I y){
    assert(y.a>0);
    if(BITS==36)return x*I(q(S,y.b).a,q(S,y.a).b);
    return {q(x.a,x.a<0?y.a:y.b).a,q(x.b,x.b>0?y.a:y.b).b};
}
I sq(I x){
    I y=x*x;
    return {max(0LL,y.a),y.b};
}
I root(I v){
    assert(v.a>0);
    auto bound=[](L x){
        L m=L(sqrt(double(x)*S));
        while(W(m)*m>W(x)*S)--m;
        while(W(m+1)*(m+1)<=W(x)*S)++m;
        return m;
    };
    return {bound(v.a),bound(v.b)+1};
}
I half(I v,int k){
    L mid=(v.a+v.b)>>1;
    return k?I(mid,v.b):I(v.a,mid);
}
const L N=1000000;
const I PI(q(3141592653589793,1000000000000000).a,q(3141592653589794,1000000000000000).b);
double mid(I x){return double(x.a+x.b)/(2*S);}
I upperRoot(I x){return x.b?root({1,x.b}):I(0);}
struct Trig{I c,s; Trig prime(){return {-s,c};}};
Trig lut[2049];
void init(){
    for(L i=0;i<=2048;++i){
        I x=q(i,512),u=sq(x),a=1,b=1;
        // Degree 32 and 33. 4^33/33! < 2^-40.
        for(int j=32;j>0;j-=2){
            a=1-a*u*q(1,j*(j-1));
            b=1-b*u*q(1,j*(j+1));
        }
        lut[i]={a+I(-1,1),b*x+I(-1,1)};
    }
}
Trig trig(I x){
    L i=((x.a+x.b)*256+S/2)>>BITS;
    assert(i>=0 && i<=2048);
    auto [c,s]=lut[i];
    I t=x-I(i*S/512,i*S/512);
    L r=(sq(t).b+1)/2;
    // Taylor at nearest tabulated midpoint. Second derivatives bounded by 1.
    auto limit=[&](I v){return I(max(-S,v.a-r),min(S,v.b+r));};
    return {limit(c-t*s),limit(s+t*c)};
}
struct V {I x,y; I norm(){return sq(x)+sq(y);} };
I dot(V a,V b){return a.x*b.x+a.y*b.y;}
using T=array<I,3>;
using A=array<Trig,3>;
const I lo=q(72619,N),hi=q(171010,N),cap=q(316248,N);
const I mindx=q(11,10),maxdx=q(34,10);
const I LOW=q(19,10),R=q(18,10),G=q(16,10),coef=(root(31)-2)/3;
I inner(T a,T b){
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
I norm2(T a){return sq(a[0])+sq(a[1])+sq(a[2]);}
T cross(T a,T b){
    T c;
    for(int i=0;i<3;++i)c[i]=a[(i+1)%3]*b[(i+2)%3]-a[(i+2)%3]*b[(i+1)%3];
    return c;
}
T apply(T z){
    I s=coef*(z[0]+z[1]+z[2]);
    for(auto &i:z)i=(2*i+s)*q(1,1000);
    return z;
}
struct Region {
    T n,d;
};
I centre(I v){L x=(v.a+v.b)/2;return I(x,x);}
T centre(T v){for(auto &x:v)x=centre(x);return v;}
struct Aff {I b;array<I,6> g;};
struct Lens {
    I a,x,y,z,g,h,l,r,k;
    T w,u; I air,sub;
    Lens(T n,int channel){
        I t=channel?q(1,2):0;
        auto adm=[&](I m){
            I j=root(sq(m)-t);
            return channel==2?j+t/j:j;
        };
        I f=air=adm(1),e=sub=adm(q(348,100));
        for(int i=0;i<3;++i){
            w[i]=2*PI*root(sq(n[i])-t);
            u[i]=adm(n[i]);
        }
        k=4*f*e;a=f-e;
        auto b=[&](int i,int j){return e*u[i]/u[j]-f*u[j]/u[i];};
        x=b(0,1);y=b(0,2);z=b(1,2);
        auto v=[&](I p){return p-f*e/p;};
        g=v(u[0]);h=v(u[1]);l=v(u[2]);r=-v(u[0]*u[2]/u[1]);
    }
    V field(A u){
        auto [c,s]=u[0];
        auto [b,t]=u[1];
        auto [p,o]=u[2];
        return {(a*c*b+x*s*t)*p+(y*s*b+z*c*t)*o,
                (g*s*b+h*c*t)*p+(l*c*b+r*s*t)*o};
    }
    A phase(T d,I inv){
        return {trig(w[0]*d[0]*inv),trig(w[1]*d[1]*inv),trig(w[2]*d[2]*inv)};
    }
    I power(A u){
        I F=field(u).norm();
        return {q(F.a,F.a+k.b).a,q(F.b,F.b+k.a).b};
    }
    // Projected field gradient in standard Gaussian coordinates.
    T grad(A u,V m,I inv){
        T b;
        for(int i=0;i<3;++i){
            auto t=u;t[i]=u[i].prime();
            b[i]=dot(field(t),m)*w[i]*inv;
        }
        return apply(b);
    }
    // Derivatives of a fixed projection for TE or normal.
    Aff linear(T n,T d,I inv,V m){
        A a=phase(d,inv);
        auto [c,s]=a[0];auto [b,t]=a[1];auto [p,o]=a[2];
        auto plus=[&](I x){return x+air*sub/x;};
        auto sign=[&](int i,int j){return sub*u[i]/u[j]+air*u[j]/u[i];};
        I dx=sign(0,1)*m.x*s*t*p,dy=sign(0,2)*m.x*s*b*o,dz=sign(1,2)*m.x*c*t*o;
        I dr=-plus(u[0]*u[2]/u[1])*m.y*s*t*o;
        T grad={dx+dy+dr+plus(u[0])*m.y*s*b*p,-dx+dz-dr+plus(u[1])*m.y*c*t*p,
                -dy-dz+dr+plus(u[2])*m.y*c*b*o};
        Aff r;
        for(int i=0;i<3;++i){
            A q=a;q[i]=a[i].prime();
            I g=r.g[i+3]=dot(field(q),m)*w[i]*inv;
            r.g[i]=(grad[i]+g*d[i])*n[i]/sq(u[i]);
        }
        return r;
    }
    Aff meanGrad(Region v){
        Lens c(centre(v.n),0);
        Aff r;
        I v2;
        for(int i:{145,150,155,160,165}){
            I inv=q(100,i);
            V g=c.field(c.phase(centre(v.d),inv));
            V m{centre(g.x),centre(g.y)};
            auto t=linear(v.n,v.d,inv,m);
            v2=v2+m.norm();
            r.b=r.b+dot(m,g);
            for(int j=0;j<6;++j)r.g[j]=r.g[j]+t.g[j];
        }
        r.b=r.b-upperRoot(v2*k*q(1,99));
        return r;
    }
    // First move in the transverse disk, then along its axis.
    bool fails(T d,I inv,Region box,Aff* branch,bool show=false){
        A a0=phase(d,inv);
        T q0=grad(a0,field(a0),inv),e,v;
        double p=0;
        for(auto i:q0)p+=mid(i)*mid(i);
        if(p<1e-15)return false;
        for(int i=0;i<3;++i)e[i]=q(L(mid(q0[i])*N/sqrt(p)),N);
        if(show)for(auto i:e)printf("%.17g ",mid(i));
        I b=root(norm2(e));
        for(auto &j:e)j=j/b;
        v=apply(e);
        T u=d;
        for(int i=0;i<3;++i)u[i]=u[i]+LOW*v[i];
        A z=phase(u,inv);
        V f=field(z);
        if(!branch && (f.norm()*49).a<=k.b)return false;
        V m{{(f.x.a+f.x.b)/2,(f.x.a+f.x.b)/2},{(f.y.a+f.y.b)/2,(f.y.a+f.y.b)/2}};
        T tube=u;
        for(int i=0;i<3;++i){
            I sigma=q(13,N)-sq(v[i]);
            I width=R*upperRoot(sigma);
            u[i]=u[i]+I(-width.b,width.b);
            tube[i]=u[i]+I(0,G.b)*v[i];
        }
        I gain=inner(grad(phase(tube,inv),m,inv),e);
        T t;
        A aa=phase(u,inv);
        for(int i=0;i<3;++i){
            A a=aa;a[i]=aa[i].prime();
            I d=dot(field(a),m)*w[i]*inv;
            T b{};b[i]=1;
            T l=cross(apply(b),e);
            for(int j=0;j<3;++j)t[j]=t[j]+l[j]*d;
        }
        I loss=norm2(t);
        I penalty=R*upperRoot(loss)-I(0,G.b)*gain;
        I lower=dot(f,m)-penalty;
        if(show)printf("%.17g %.17g %.17g ",mid(m.x),mid(m.y),lower.a/double(S));
        if(lower.a>0 && (49*sq(lower)).a>(k*m.norm()).b)return true;
        if(branch){
            Lens a(centre(box.n),1);
            T base=centre(d);
            for(int i=0;i<3;++i){
                base[i]=base[i]+LOW*v[i];
                d[i]=d[i]+LOW*v[i];
            }
            *branch=linear(box.n,d,inv,m);
            branch->b=dot(a.field(a.phase(base,inv)),m)-penalty-upperRoot(m.norm()*k*q(1,49));
        }
        return false;
    }
};
// Weighted supports of the normal field, shifted TE field and total thickness.
bool dual(Region v,Aff a,Aff b){
    array<I,6> r{v.n[0],v.n[1],v.n[2],v.d[0],v.d[1],v.d[2]};
    I slack=centre(v.d[0])+centre(v.d[1])+centre(v.d[2])-cap;
    for(auto &x:r)x=x-centre(x);
    for(int j:{0,2,4,8,16,32,64,1,128}){
        I z=q(j,16),u=a.b*z+b.b;
        T g;
        for(int i=0;i<3;++i){
            u=u+(a.g[i]*z+b.g[i])*r[i];
            g[i]=a.g[i+3]*z+b.g[i+3];
        }
        for(int i=-1;i<3;++i){
            I y=i<0?I(0):-centre(g[i]);
            if(y.a<0)continue;
            I f=u+y*slack;
            for(int k=0;k<3;++k)f=f+(g[k]+y)*r[k+3];
            if(f.a>0)return true;
        }
    }
    return false;
}
int classify(Region &v,int depth){
    auto &d=v.d;
    if((d[0]+d[1]+d[2]).a>cap.b)return 1;
    for(int i=0;i<3;++i)d[i].b=min(d[i].b,cap.b-d[(i+1)%3].a-d[(i+2)%3].a);
    auto a=Lens(v.n,0);
    I acc;
    for(int i:{155,145,165,150,160}){
        acc=acc+a.power(a.phase(d,q(100,i)));
        if(acc.a>q(1,100).b)return 2;
    }
    auto e=Lens(v.n,1);
    auto h=Lens(v.n,2);
    acc=0;
    for(int i:{165,145,155,150,160}){
        acc=acc+e.power(e.phase(d,q(100,i)))+h.power(h.phase(d,q(100,i)));
        if(acc.a>q(1,10).b)return 3;
    }
    if(depth>=26){
        Aff b;bool refine=depth>=28;
        if(e.fails(d,I(q(20,33).a,q(2560,4223).b),v,refine?&b:nullptr))return 4;
        if(e.fails(d,I(q(2560,3713).a,q(20,29).b),v,nullptr))return 5;
        if(refine && dual(v,a.meanGrad(v),b))return 6;
    }
    return 0;
}
L total,c[90][8];
void visit(Region v,int i){
    int why=++total>=10000000?0:classify(v,i);
    if(why || i>=70 || total>=10000000){++c[i][why];return;}
    int j=0;
    double w=0;
    for(int t=0;t<3;++t){
        double m=mid(v.n[t]),d=mid(v.d[t]);
        double x=(v.n[t].b-v.n[t].a)*(d+0.18/m),y=(v.d[t].b-v.d[t].a)*m;
        if(x>w){w=x;j=t;}
        if(y>w){w=y;j=t+3;}
    }
    for(int b:{0,1}){
        auto r=v;
        auto &u=j<3?r.n[j]:r.d[j-3];
        u=half(u,b);
        visit(r,i+1);
    }
}
int main(int argc,char**argv){
    init();
    if(argc==1){
        auto show=[](I x){printf("%.17g %.17g ",x.a/double(S),x.b/double(S));};
        L a,b,c,d,f,g,l;
        while(scanf("%lld%lld%lld%lld%lld%lld%lld",&a,&b,&c,&d,&f,&g,&l)==7){
            T n{q(a,N),q(b,N),q(c,N)},t{q(d,N),q(f,N),q(g,N)};
            I w=q(N,l);
            for(int j:{0,1,2}){
                Lens u(n,j);
                A p=u.phase(t,w);
                show(u.power(p));
                V v=u.field(p);
                show(v.x);show(v.y);
                if(j!=2)for(V m:{V{1,0},V{0,1}})
                    for(auto i:u.linear(n,t,w,m).g)show(i);
            }
            Aff branch;
            bool ok=Lens(n,1).fails(t,w,{n,t},&branch,true);
            printf("%d\n",int(ok));
        }
        return 0;
    }
    int p=atoi(argv[1]);
    assert(0<=p && p<256);
    I n(mindx.a,maxdx.b),d(lo.a,hi.b);
    Region v{{n,n,n},{d,d,d}};
    for(int i=0;i<8;++i)v.n[i%3]=half(v.n[i%3],(p>>i)&1);
    visit(v,8);
    printf("%d %lld",p,total);
    for(int i=8;i<=70;++i)for(int k=0;k<=6;++k)
        if(c[i][k])printf(" %d:%d:%lld",i,k,c[i][k]);
    puts("");
}
