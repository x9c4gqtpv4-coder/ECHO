/* Fused 8-bit projection. The grid estimator and bilinear weights are shared
 * with edge_detail.py. Each cell owns a disjoint part of the output. */
#include <stdint.h>
#include <math.h>

static inline float clip(float x, float lo, float hi) {
    return x < lo ? lo : x > hi ? hi : x;
}
static inline float ramp(float v) {
    float x = clip(v, 0, 1);
    return x*x*(3-2*x);
}

void echo_edge_v2(int h, int w, int step, int guard, const uint8_t *src,
                  uint8_t *mask, uint8_t *clean, const uint8_t *core,
                  const float *fields, const float *weights, uint64_t *counts) {
    int stride = ((w+step-1)/step+2)*9, guards = (w+guard-1)/guard;
    uint64_t supported=0, changed=0;
    for (int i=0; i<=(h+step-1)/step; ++i) {
        for (int j=0; j<=(w+step-1)/step; ++j) {
            const float *p=fields+i*stride+j*9, *s=p+stride;
            if (p[8]<=0 && p[17]<=0 && s[8]<=0 && s[17]<=0) continue;
            for (int dy=0; dy<step; ++dy) {
                int y=(i-1)*step+step/2+dy;
                if (y<0 || y>=h) continue;
                for (int dx=0; dx<step; ++dx) {
                    int x=(j-1)*step+step/2+dx;
                    if (x<0 || x>=w) continue;
                    const float *k=weights+(dy*step+dx)*4;
                    float f[9];
                    for (int t=0; t<9; ++t)
                        f[t]=p[t]*k[0]+p[t+9]*k[1]+s[t]*k[2]+s[t+9]*k[3];
                    float weight=f[8];
                    if (weight<=0) continue;
                    ++supported;
                    int idx=y*w+x;
                    float a=mask[idx]/255.f;
                    if (a>=.98f && core[(y/guard)*guards+x/guard]) continue;
                    float scale=1.f/fmaxf(weight,1e-6f), d[3], dot=0, sep=0, norm=0;
                    for (int c=0; c<3; ++c) {
                        d[c]=src[idx*3+c]-f[c]*scale;
                        float v=f[c+3]*scale;
                        dot+=d[c]*v;
                        sep+=v*v;
                        norm+=d[c]*d[c];
                    }
                    sep=fmaxf(1,sep);
                    float q=clip(dot/sep,0,1), inv=(1-q)*(1-q), vf=f[6]*scale, vb=f[7]*scale;
                    float residual=norm-q*(2*dot-q*sep);
                    float slack=dot<0 && vb>300 && vf<.01f*sep ? fminf(4*vb,.20f*sep) : 0;
                    weight*=1-ramp((residual-36-vf*q*q-vb*inv-slack)/(64+.04f*sep));
                    if (q>a) {
                        float floor=3+13*ramp(vb/24+sep/2048);
                        weight*=ramp((q*q*sep-floor-4*vb)/(2*floor+3*vb));
                    }
                    float cloth=ramp((a-.8f)*5)*ramp((q-.35f)/.25f);
                    weight*=1-cloth*(1-ramp((inv*sep-16-3*vf)/(32+3*vf)));
                    weight*=1-ramp((a-.93f)/.06f)*ramp((q-.22f)/.32f);
                    weight*=1-ramp((a-.78f)/.18f)*(1-ramp((weight-.32f)/.36f));
                    float alpha=clip(a+weight*(q-a),0,1);
                    changed+=fabsf(alpha-a)>.5f/255;
                    mask[idx]=(uint8_t)nearbyintf(alpha*255);
                    if (clean && alpha>=1.f/255 && alpha<254.f/255) {
                        float kfg=weight*(1-alpha);
                        float stable=(1-ramp(vf/90))*(1-ramp((residual-4)/(32+.0008f*sep)));
                        stable*=1-ramp(fabsf(q-alpha)/.10f);
                        float amp=kfg*(1-ramp((vb-24)/120))/fmaxf(alpha,.20f);
                        for (int c=0; c<3; ++c) {
                            float bounded=clip(amp*d[c],-80,80);
                            float shift=bounded+stable*(kfg*(f[c+3]*scale)-bounded);
                            float val=src[idx*3+c]+shift;
                            clean[idx*3+c]=(uint8_t)nearbyintf(clip(val,0,255));
                        }
                    }
                }
            }
        }
    }
    counts[0]=supported;
    counts[1]=changed;
}
