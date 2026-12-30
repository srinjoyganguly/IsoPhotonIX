#include "cylinder_intervals.h"
using T=array<I,4>;
using A=array<Trig,4>;
const I lo=q(72619,N),hi=q(87872,N),cap=q(305729,N);
const I mindx=q(11,10),maxdx=q(34,10);
const I LOW=q(19,10),R=q(21,10),G=q(16,10),coef=(root(40)-2)/4;
I inner(T a,T b){
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3];
}
I norm2(T a){return sq(a[0])+sq(a[1])+sq(a[2])+sq(a[3]);}
T apply(T z){
    I s=coef*(z[0]+z[1]+z[2]+z[3]);
    for(auto &i:z)i=(2*i+s)*q(1,1000);
    return z;
}
struct Region {
    T n,d;
};
I centre(I v){L x=(v.a+v.b)/2;return I(x,x);}
T centre(T v){for(auto &x:v)x=centre(x);return v;}
struct Aff {I b;array<I,8> g;};
struct Lens {
    I k,cc[16],dd[16];
    T w,u;
    Lens(T n,int channel){
        I t=channel?q(1,2):0;
        auto adm=[&](I m){
            I j=root(sq(m)-t);
            return channel==2?j+t/j:j;
        };
        I f=adm(1),e=adm(q(348,100));
        for(int i=0;i<4;++i){
            w[i]=2*PI*root(sq(n[i])-t);
            u[i]=adm(n[i]);
        }
        k=4*f*e;
        // Each sine selects an off-diagonal factor. Z alternates y_i and
        // its reciprocal. dd is the coefficient derivative in log Z.
        for(int mask=0;mask<16;++mask){
            I z=1;
            int count=0;
            for(int j=0;j<4;++j)if(mask>>j&1)
                z=count++%2?z/u[j]:z*u[j];
            I a=count%2?z:f/z,b=count%2?f*e/z:e*z;
            cc[mask]=count&2?b-a:a-b;
            dd[mask]=count%2? a+b:-(a+b);
            if(count&2)dd[mask]=-dd[mask];
        }
    }
    T pairwise(Trig a,Trig b){
        return {a.c*b.c,a.s*b.c,a.c*b.s,a.s*b.s};
    }
    V field(A u){
        T p=pairwise(u[0],u[1]),q=pairwise(u[2],u[3]);
        V f;
        for(int j=0;j<16;++j){
            I &v=__builtin_parity(j)?f.y:f.x;
            v=v+p[j&3]*q[j>>2]*cc[j];
        }
        return f;
    }
    A phase(T d,I inv){
        A p;
        for(int i=0;i<4;++i)p[i]=trig(w[i]*d[i]*inv);
        return p;
    }
    I power(A u){
        I F=field(u).norm();
        return {q(F.a,F.a+k.b).a,q(F.b,F.b+k.a).b};
    }
    // Projected field gradient in standard Gaussian coordinates.
    T grad(A u,V m,I inv){
        T b;
        for(int i=0;i<4;++i){
            auto t=u;t[i]=u[i].prime();
            b[i]=dot(field(t),m)*w[i]*inv;
        }
        return apply(b);
    }
    // Derivatives of a fixed projection for TE or normal.
    Aff linear(T n,T d,I inv,V m){
        A a=phase(d,inv);
        T p=pairwise(a[0],a[1]),b=pairwise(a[2],a[3]);
        T grad;
        for(int j=1;j<16;++j){
            I v=(__builtin_parity(j)?m.y:m.x)*dd[j]*p[j&3]*b[j>>2];
            for(int t=0;t<4;++t)if(j>>t&1){
                grad[t]=grad[t]+v;
                v=-v;
            }
        }
        Aff r;
        for(int i=0;i<4;++i){
            A q=a;q[i]=a[i].prime();
            I g=r.g[i+4]=dot(field(q),m)*w[i]*inv;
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
            for(int j=0;j<8;++j)r.g[j]=r.g[j]+t.g[j];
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
        for(int i=0;i<4;++i)e[i]=q(L(mid(q0[i])*N/sqrt(p)),N);
        if(show)for(auto i:e)printf("%.17g ",mid(i));
        I b=root(norm2(e));
        for(auto &j:e)j=j/b;
        v=apply(e);
        T u=d;
        for(int i=0;i<4;++i)u[i]=u[i]+LOW*v[i];
        A z=phase(u,inv);
        V f=field(z);
        if(!branch && (f.norm()*49).a<=k.b)return false;
        V m{{(f.x.a+f.x.b)/2,(f.x.a+f.x.b)/2},{(f.y.a+f.y.b)/2,(f.y.a+f.y.b)/2}};
        T tube=u;
        for(int i=0;i<4;++i){
            I sigma=q(13,N)-sq(v[i]);
            I width=R*upperRoot(sigma);
            u[i]=u[i]+I(-width.b,width.b);
            tube[i]=u[i]+I(0,G.b)*v[i];
        }
        I gain=inner(grad(phase(tube,inv),m,inv),e);
        // Six pairwise minors give the norm of the gradient transverse to e.
        array<I,6> t;
        A aa=phase(u,inv);
        for(int i=0;i<4;++i){
            A a=aa;a[i]=aa[i].prime();
            I d=dot(field(a),m)*w[i]*inv;
            T b{};b[i]=1;
            T l=apply(b);
            int h=0;
            for(int j=0;j<4;++j)for(int k=0;k<j;++k){
                t[h]=t[h]+(l[j]*e[k]-l[k]*e[j])*d;
                ++h;
            }
        }
        I loss=0;
        for(auto g:t)loss=loss+sq(g);
        I penalty=R*upperRoot(loss)-I(0,G.b)*gain;
        I lower=dot(f,m)-penalty;
        if(show)printf("%.17g %.17g %.17g ",mid(m.x),mid(m.y),lower.a/double(S));
        if(lower.a>0 && (49*sq(lower)).a>(k*m.norm()).b)return true;
        if(branch){
            Lens a(centre(box.n),1);
            T base=centre(d);
            for(int i=0;i<4;++i){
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
    array<I,8> r{v.n[0],v.n[1],v.n[2],v.n[3],v.d[0],v.d[1],v.d[2],v.d[3]};
    I slack=centre(v.d[0])+centre(v.d[1])+centre(v.d[2])+centre(v.d[3])-cap;
    for(auto &x:r)x=x-centre(x);
    for(int j:{0,2,4,8,16,32,64,1,128}){
        I z=q(j,16),u=a.b*z+b.b;
        T g;
        for(int i=0;i<4;++i){
            u=u+(a.g[i]*z+b.g[i])*r[i];
            g[i]=a.g[i+4]*z+b.g[i+4];
        }
        for(int i=-1;i<4;++i){
            I y=i<0?I(0):-centre(g[i]);
            if(y.a<0)continue;
            I f=u+y*slack;
            for(int k=0;k<4;++k)f=f+(g[k]+y)*r[k+4];
            if(f.a>0)return true;
        }
    }
    return false;
}
int classify(Region &v,int depth){
    auto &d=v.d;
    if((d[0]+d[1]+d[2]+d[3]).a>cap.b)return 1;
    for(int i=0;i<4;++i)d[i].b=min(d[i].b,cap.b-d[(i+1)%4].a-d[(i+2)%4].a-d[(i+3)%4].a);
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
    if(depth>=18){
        Aff b;bool refine=depth>=19;
        if(e.fails(d,I(q(20,33).a,q(2560,4223).b),v,refine?&b:nullptr))return 4;
        if(e.fails(d,I(q(2560,3713).a,q(20,29).b),v,nullptr))return 5;
        if(refine){
            Aff normal=a.meanGrad(v);
            if(dual(v,normal,b) || dual(v,normal,Aff{}))return 6;
        }
    }
    return 0;
}
L total,c[90][8];
void visit(Region v,int i){
    int why=++total+i>=9999999?0:classify(v,i);
    if(why || i>=70 || total+i>=9999999){++c[i][why];return;}
    int j=0;
    double w=0;
    for(int t=0;t<4;++t){
        double m=mid(v.n[t]),d=mid(v.d[t]);
        double x=(v.n[t].b-v.n[t].a)*(d+0.18/m),y=(v.d[t].b-v.d[t].a)*m*0.65;
        if(x>w){w=x;j=t;}
        if(y>w){w=y;j=t+4;}
    }
    for(int b:{0,1}){
        auto r=v;
        auto &u=j<4?r.n[j]:r.d[j-4];
        u=half(u,b);
        visit(r,i+1);
    }
}
I single(I n,I d,I inv){
    // Half angle keeps the argument below four radians.
    auto [a,b]=trig(PI*n*d*inv);
    I y=q(348,100);
    V z{(1-y)*(sq(a)-sq(b)),2*a*b*(n-y/n)};
    I f=z.norm(),k=4*y;
    return {q(f.a,f.a+k.b).a,q(f.b,f.b+k.a).b};
}
void one(I n,I d,int i){
    bool budget=++total+i<9999999;
    I r;
    if(budget)for(int j:{145,150,155,160,165})r=r+single(n,d,q(100,j));
    if(r.a>q(1,100).b){++c[i][2];return;}
    if(!budget || i>=70){++c[i][0];return;}
    for(int j:{0,1}){
        if(i%2)one(half(n,j),d,i+1);
        else one(n,half(d,j),i+1);
    }
}
void checks(){
    auto show=[](I x){printf("%.17g %.17g ",x.a/double(S),x.b/double(S));};
    L row[10];
    while(true){
        for(auto &x:row)if(scanf("%lld",&x)!=1)return;
        T n,t;
        for(int j=0;j<4;++j){n[j]=q(row[j],N);t[j]=q(row[j+4],N);}
        I w=q(N,row[8]);
        show(single(n[0],q(row[9],N),w));
        for(int j:{0,1,2}){
            Lens u(n,j);
            A p=u.phase(t,w);
            show(u.power(p));
            V z=u.field(p);
            show(z.x);show(z.y);
            if(j!=2)for(V m:{V{1,0},V{0,1}})
                for(auto v:u.linear(n,t,w,m).g)show(v);
        }
        Aff branch;
        bool ok=Lens(n,1).fails(t,w,{n,t},&branch,true);
        printf("%d\n",int(ok));
    }
}
int main(int argc,char**argv){
    init();
    if(argc==1){checks();return 0;}
    int p=atoi(argv[1]);
    assert(-1<=p && p<4096);
    I n(mindx.a,maxdx.b),d(lo.a,hi.b);
    if(p==-1)one(n,I(q(6,100).a,q(32,100).b),0);
    else{
        Region v{{n,n,n,n},{d,d,d,d}};
        for(int i=0;i<12;++i)v.n[i%4]=half(v.n[i%4],(p>>i)&1);
        visit(v,12);
    }
    printf("%d %lld",p,total);
    for(int i=0;i<=70;++i)for(int k=0;k<=6;++k)
        if(c[i][k])printf(" %d:%d:%lld",i,k,c[i][k]);
    puts("");
}
