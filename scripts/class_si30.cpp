// Cover the two-layer design box. Integer endpoints in units of 2^-BITS.
// g++ -std=c++20 -O3 scripts/class_si30.cpp -o /tmp/cover
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <utility>
using namespace std;
using L=long long;
using W=__int128;
#ifndef BITS
#define BITS 36
#endif
constexpr L S=1LL<<BITS;
struct I { L a,b; I(L x=0):a(x*S),b(x*S){} I(L l,L h):a(l),b(h){} };
I operator+(I x,I y){return {x.a+y.a,x.b+y.b};}
I operator-(I x,I y){return {x.a-y.b,x.b-y.a};}
I operator-(I x){return {-x.b,-x.a};}
I operator*(I x,I y){
    W a=W(x.a)*y.a,b=W(x.a)*y.b,c=W(x.b)*y.a,d=W(x.b)*y.b;
    return {L(min({a,b,c,d})>>BITS),L(-((-max({a,b,c,d}))>>BITS))};
}
I q(L x,L y){
    assert(y>0);
    if(x<0)return -q(-x,y);
    return {L(W(x)*S/y),L((W(x)*S+y-1)/y)};
}
I operator/(I x,I y){
    assert(y.a>0);
    return x*I(q(S,y.b).a,q(S,y.a).b);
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
const I PI=q(3141592653589793LL,1000000000000000LL)+I(0,1);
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
struct Stack {
    I n,m,d,e;
    Stack child(int j,int k){
        Stack v=*this;
        I &t=j==0?v.n:j==1?v.m:j==2?v.d:v.e;
        t=half(t,k);
        return v;
    }
};
struct Optical {
    I a,b,g,h,K,w,z;
    Optical(Stack v,int channel){
        I t=channel?q(1,2):I(0);
        auto y=[&](I n){
            I u=root(sq(n)-t);
            return channel==2 ? u+t/u : u;
        };
        I j=y(1),k=y(q(348,100)),x=y(v.n),r=y(v.m);
        w=2*PI*root(sq(v.n)-t);
        z=2*PI*root(sq(v.m)-t);
        a=j-k; b=k*x/r-j*r/x;
        g=x-j*k/x; h=r-j*k/r;
        K=4*j*k;
    }
    V field(Trig p,Trig t){
        return {a*p.c*t.c+b*p.s*t.s,g*p.s*t.c+h*p.c*t.s};
    }
    I power(I d,I e){
        I f=field(trig(w*d),trig(z*e)).norm();
        return {q(f.a,f.a+K.b).a,q(f.b,f.b+K.a).b};
    }
    I mean(Stack v){
        I sum=0;
        for(int l=145;l<=165;l+=5)sum=sum+power(v.d*q(100,l),v.e*q(100,l));
        return sum*q(1,5);
    }
    // Half Hessian of |field|^2 in one-way optical phases.
    void curvature(I d,I e,I &xx,I &yy,I &xy){
        auto p=trig(w*d),t=trig(z*e);
        V f=field(p,t),u=field(p.prime(),t),v=field(p,t.prime());
        xx=u.norm()-f.norm(); yy=v.norm()-f.norm();
        xy=dot(u,v)+dot(f,field(p.prime(),t.prime()));
    }
    bool convex(I d,I e,int depth=0){
        I x,y,t;
        curvature(d,e,x,y,t);
        if(x.a>=0 && y.a>=0 && (x*y-sq(t)).a>=0)return true;
        if(depth==8 || x.b<0 || y.b<0)return false;
        for(int k:{0,1})
            if(!(depth%2 ? convex(half(d,k),e,depth+1) : convex(d,half(e,k),depth+1)))return false;
        return true;
    }
};
constexpr L N=1000000;
double mid(I x){return double(x.a+x.b)/(2*S);}
int witness(Optical u,Stack v,I inv){
    u.w=u.w*inv;u.z=u.z*inv;
    auto a=trig(v.d*u.w),b=trig(v.e*u.z);
    V f=u.field(a,b);
    double x=mid(dot(f,u.field(a.prime(),b)))*mid(u.w);
    double y=mid(dot(f,u.field(a,b.prime())))*mid(u.z);
    const I r=q(12620,1000000);
    for(int shared:{1,0}){
        // Floats only suggest a direction. Check its norm using integers.
        double p=shared?sqrt(11.)*(x+y):x,t=shared?sqrt(2.)*(x-y):y;
        double scale=N/max(1e-20,hypot(p,t));
        L i=L(p*scale),j=L(t*scale);
        if(i*i+j*j>N*N)continue;
        I h=root(shared?11:13)*q(2*i,1000*N),k=root(shared?2:13)*q(2*j,1000*N);
        I d=v.d+(shared?h+k:h),e=v.e+(shared?h-k:k);
        if(u.power(d,e).a>q(2,100).b && u.convex(v.d+I(-r.b,r.b),v.e+I(-r.b,r.b)))
            return shared?1:2;
    }
    return 0;
}
int rule(Stack v,int level){
    if((v.d+v.e).a>q(326784,1000000).b)return 1;
    Optical normal(v,0);
    if(normal.mean(v).a>q(2,1000).b)return 2;
    Optical te(v,1),tm(v,2);
    if((te.mean(v)+tm.mean(v)).a>q(2,100).b)return 3;
    if(level>=16){
        int c=0;
        for(auto u:{te,tm,normal})for(auto l:{1649609375LL,1450390625LL}){
            int k=witness(u,v,q(1000000000,l));
            if(k)return 4+2*c+k-1;
            ++c;
        }
    }
    return 0;
}
L counts[66][16],visits=0,limit;
int depth;
void cover(Stack v,int i){
    int reason=visits<limit ? rule(v,i) : 0;
    ++visits;
    if(reason || i>=depth || visits>=limit){++counts[i][reason];return;}
    for(int k:{0,1})cover(v.child(i%4,k),i+1);
}
int main(int argc,char**argv){
    init();
    if(argc==1){
        L n,m,d,e,l;int c;
        while(scanf("%lld%lld%lld%lld%lld%d",&n,&m,&d,&e,&l,&c)==6){
            Stack v={q(n,N),q(m,N),q(d,N),q(e,N)};
            Optical u(v,c);
            u.w=u.w*q(N,l);u.z=u.z*q(N,l);
            I x,y,t;
            u.curvature(v.d,v.e,x,y,t);
            for(auto a:{u.power(v.d,v.e),x,y,t})printf("%.17g %.17g ",a.a/double(S),a.b/double(S));
            puts("");
        }
        return 0;
    }
    assert(argc==5);
    int a=atoi(argv[1]),b=atoi(argv[2]);
    depth=atoi(argv[3]);limit=atoll(argv[4]);
    assert(0<=a && a<b && b<=256 && depth>=8 && depth<=64);
    for(int p=a;p<b;++p){
        Stack v={{q(11,10).a,q(34,10).b},{q(11,10).a,q(34,10).b},
                 {q(72619,N).a,q(254165,N).b},{q(72619,N).a,q(254165,N).b}};
        for(int i=0;i<8;++i)v=v.child(i%4,(p>>i)&1);
        cover(v,8);
        printf("%d %lld",p,visits);
        for(int i=8;i<=depth;++i)for(int k=0;k<16;++k)if(counts[i][k]){
            printf(" %d:%d:%lld",i,k,counts[i][k]);counts[i][k]=0;
        }
        puts("");fflush(stdout);
    }
}
