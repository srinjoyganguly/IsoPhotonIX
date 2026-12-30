// Reuse integer outward rounding and bounded phase functions.
#define main two_layer_main
#include "class_si30.cpp"
#undef main
#include <array>
using T=array<I,3>;
struct Case {
    T d,u;
    I air=root(q(1,2)),sub=root(sq(q(348,100))-q(1,2));
    I sigma=root(13),a=root(q(88,13)),b=root(q(62,11));
    bool shared;
    int levels;
    L mass=0,nodes=0,fail=0,unresolved=0;
    T layers(T z){
        I x=sigma*z[0],y=sigma*z[1],r=sigma*z[2];
        if(shared){
            y=q(9,13)*x+a*z[1];
            r=q(9,22)*(x+y)+b*z[2];
        }
        return {d[0]+x*q(1,1000),d[1]+y*q(1,1000),d[2]+r*q(1,1000)};
    }
    I power(T t,int endpoint){
        I k=2*PI*q(10240,endpoint?16895:14849);
        V e{1,0},h{sub,0};
        for(int i=2;i>=0;--i){
            auto [c,s]=trig(t[i]*k*u[i]);
            V f=e;
            I w=s/u[i],v=s*u[i];
            e={c*e.x+w*h.y,c*e.y-w*h.x};
            h={c*h.x+v*f.y,c*h.y-v*f.x};
        }
        I f=V{air*e.x-h.x,air*e.y-h.y}.norm(),g=4*air*sub;
        return {q(f.a,f.a+g.b).a,q(f.b,f.b+g.a).b};
    }
    void cover(T z,int depth){
        ++nodes;
        T t=layers(z);
        bool physical=true;
        for(I x:t){
            if(x.b<q(6,100).a || x.a>q(32,100).b)return;
            physical&=x.a>=q(6,100).b && x.b<=q(32,100).a;
        }
        I sum=t[0]+t[1]+t[2];
        if(sum.a>q(35,100).b)return;
        physical&=sum.b<=q(35,100).a;
        I r=power(t,0),p=power(t,1);
        if(max(r.b,p.b)<=q(2,100).a)return;
        if(physical && max(r.a,p.a)>q(2,100).b){
            ++fail;
            // Integrate over the cube by Jensen's inequality.
            I exponent=0;
            for(I y:z){
                I c=(I(y.a,y.a)+I(y.b,y.b))*q(1,2);
                I halfside=I(y.b-y.a,y.b-y.a)*q(1,2);
                exponent=exponent+sq(c)+sq(halfside);
            }
            I density=1-exponent*q(1,131072);
            assert(density.a>0);
            for(int i=0;i<16;++i)density=sq(density);
            mass+=(density*q(512,1LL<<(3*depth))*q(634,10000)).a;
            return;
        }
        if(depth==levels){++unresolved;return;}
        for(int j=0;j<8;++j)
            cover({half(z[0],j&1),half(z[1],j&2),half(z[2],j&4)},depth+1);
    }
};
int main(int argc,char**argv){
    init();
    assert(argc==3);
    Case c;
    c.shared=atoi(argv[1]);
    c.levels=atoi(argv[2]);
    assert(c.levels==7 || c.levels==8);
    auto read=[](){
        L l,h;
        int n=scanf("%lld%lld",&l,&h);
        assert(n==2 && l>0 && l<=h);
        return I(l,h);
    };
    for(auto &v:c.u)v=root(sq(read())-q(1,2));
    for(auto &v:c.d)v=read();
    L x,y,z;
    while(scanf("%lld%lld%lld",&x,&y,&z)==3){
        T t=c.layers({q(x,N),q(y,N),q(z,N)});
        for(int i:{0,1}){
            I v=c.power(t,i);
            printf("%.17g %.17g ",v.a/double(S),v.b/double(S));
        }
        puts("");
    }
    I r(-4*S,4*S);
    c.cover({r,r,r},0);
    printf("%lld %lld %lld %lld\n",c.mass,c.nodes,c.fail,c.unresolved);
}
