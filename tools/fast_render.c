// Fused two-region OKLab transform. Compile without -ffast-math or FMA:
// the reference implementation rounds each matrix operation to float32.
#include <math.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stddef.h>
#include <dispatch/dispatch.h>

enum { BLOCK = 32768, GRID = 4096 };
typedef struct {
    size_t n;
    int fp;
    const void *src, *masks[2];
    void *dst;
    const float *protect, *params, *linear;
    const double *curves;
    _Atomic uint64_t edited, clipped, unauthorized;
} Job;

static inline float decode(float x) {
    return x <= .04045f ? x / 12.92f : powf((x + .055f) / 1.055f, 2.4f);
}

static inline float encode(float x) {
    return x <= .0031308f ? 12.92f*x : 1.055f*powf(x, 1.f/2.4f) - .055f;
}

static inline float unit(float x) {
    return fminf(1.f, fmaxf(0.f, x));
}

static inline double lookup(const double *curve, float L) {
    // Python supplies _bounded_luminance_curve's uniform 4097 samples.
    float pos = unit(L) * GRID;
    unsigned i = (unsigned)pos;
    if (i == GRID) return curve[GRID];
    return curve[i] + (curve[i+1]-curve[i])*(pos-i);
}

static void render_block(void *context, size_t block) {
    uint64_t keys[2048]={0}; // key 0 has zero coverage and returns before lookup
    uint8_t saved[2048][4];
    Job *job = context;
    const int fp = job->fp;
    const uint8_t *src8 = job->src;
    const float *src = job->src;
    uint8_t *dst8 = job->dst;
    float *dst = job->dst;
    const float *p = job->params;
    const size_t end = (block+1)*BLOCK < job->n ? (block+1)*BLOCK : job->n;
    uint64_t edited = 0, clipped = 0, unauthorized = 0;
    for (size_t i = block*BLOCK; i < end; ++i) {
        size_t k = i*3;
        float w[2] = {0,0};
        for (int j = 0; j < 2; ++j) {
            if (!job->masks[j]) continue;
            w[j] = fp ? ((const float *)job->masks[j])[i] * p[4*j] * (job->protect ? 1.f-job->protect[i] : 1.f)
                      : (((const uint8_t *)job->masks[j])[i]/255.f) * p[4*j];
        }
        float total = w[0]+w[1];
        if (total <= (fp ? 0.f : 1.f/255.f)) {
            for (int c=0; c<3; ++c) {
                if (fp) dst[k+c] = src[k+c];
                else dst8[k+c] = src8[k+c];
            }
            if (!fp) unauthorized += dst8[k]!=src8[k] || dst8[k+1]!=src8[k+1] || dst8[k+2]!=src8[k+2];
            continue;
        }
        edited++;
        // Within one block, an identical encoded colour with the same two
        // coverage values has exactly the same result, including clip status.
        uint64_t key=0;
        unsigned slot=0;
        if (!fp) {
            key = (uint64_t)src8[k] | (uint64_t)src8[k+1]<<8 | (uint64_t)src8[k+2]<<16;
            for (int j=0;j<2;j++) if (job->masks[j])
                key |= (uint64_t)((const uint8_t *)job->masks[j])[i] << (24+8*j);
            slot = (unsigned)((key*UINT64_C(11400714819323198485)) >> 53);
            if (key && keys[slot]==key) {
                for (int c=0;c<3;c++) dst8[k+c]=saved[slot][c];
                clipped+=saved[slot][3];
                continue;
            }
        }
        float r = fp ? decode(src[k])   : job->linear[src8[k]];
        float g = fp ? decode(src[k+1]) : job->linear[src8[k+1]];
        float b = fp ? decode(src[k+2]) : job->linear[src8[k+2]];
        float l = cbrtf(.4122214708f*r + .5363325363f*g + .0514459929f*b);
        float m = cbrtf(.2119034982f*r + .6806995451f*g + .1073969566f*b);
        float s = cbrtf(.0883024619f*r + .2817188376f*g + .6299787005f*b);
        float L = .2104542553f*l + .7936177850f*m - .0040720468f*s;
        float A = 1.9779984951f*l - 2.4285922050f*m + .4505937099f*s;
        float B = .0259040371f*l + .7827717662f*m - .8086757660f*s;
        float dl = 0, da = 0, db = 0;
        for (int j=0; j<2; ++j) {
            if (!w[j]) continue;
            double mapped = lookup(job->curves + j*(GRID+1), L);
            float cap = p[4*j+1];
            if (fp) {
                // The floating renderer applies the cap before rounding its delta.
                dl = (float)(dl + w[j]*fmin(cap, fmax(-cap, mapped-L)));
            } else {
                dl += w[j]*fminf(cap, fmaxf(-cap, (float)mapped-L));
            }
            da += w[j]*p[4*j+2];
            db += w[j]*p[4*j+3];
        }
        float norm = fp ? 1.f : fmaxf(1.f,total);
        L += dl/norm;
        A += da/norm;
        B += db/norm;
        l = L + .3963377774f*A + .2158037573f*B;
        m = L - .1055613458f*A - .0638541728f*B;
        s = L - .0894841775f*A - 1.2914855480f*B;
        l = l*l*l; m = m*m*m; s = s*s*s;
        float out[3] = {
            encode(4.0767416621f*l - 3.3077115913f*m + .2309699292f*s),
            encode(-1.2684380046f*l + 2.6097574011f*m - .3413193965f*s),
            encode(-.0041960863f*l - .7034186147f*m + 1.7076147010f*s)
        };
        int outside = 0, original_ok = 1;
        for (int c=0; c<3; ++c) {
            if (fp) {
                outside |= out[c] < 0 || out[c] > 1;
                dst[k+c] = unit(out[c]);
            } else {
                outside |= out[c] < -1e-6f || out[c] > 1.f+1e-6f;
                original_ok &= src8[k+c] > 1 && src8[k+c] < 254;
                dst8[k+c] = (uint8_t)nearbyintf(255.f * unit(out[c]));
            }
        }
        clipped += outside && original_ok;
        if (!fp) {
            keys[slot]=key;
            for (int c=0;c<3;c++) saved[slot][c]=dst8[k+c];
            saved[slot][3]=(uint8_t)(outside && original_ok);
        }
    }
    atomic_fetch_add_explicit(&job->edited, edited, memory_order_relaxed);
    atomic_fetch_add_explicit(&job->clipped, clipped, memory_order_relaxed);
    atomic_fetch_add_explicit(&job->unauthorized, unauthorized, memory_order_relaxed);
}

void echo_render_v1(size_t pixels, int fp, const void *src, void *dst,
                    const void *a, const void *b, const float *protect,
                    const double *curves, const float *params, const float *linear,
                    uint64_t *counts) {
    Job job = {.n=pixels, .fp=fp, .src=src, .dst=dst, .masks={a,b},
               .protect=protect, .curves=curves, .params=params, .linear=linear};
    dispatch_apply_f((pixels+BLOCK-1)/BLOCK, DISPATCH_APPLY_AUTO, &job, render_block);
    counts[0]=job.edited;
    counts[1]=job.clipped;
    counts[2]=job.unauthorized;
}

// Apply a sparse grid of endpoint colour shifts only at trusted mixed pixels.
// A tile has the same ownership and centre coordinates as echo_edge_v2.
void echo_mix_v1(int h, int w, int step, float bg, float fg,
                 const uint8_t *src, uint8_t *dst, const uint8_t *mask,
                 const float *grid, uint64_t *counts) {
    int rows=(h+step-1)/step, cols=(w+step-1)/step, stride=(cols+2)*13;
    uint64_t evaluated=0, changed=0;
    for (int i=0; i<=rows; ++i) for (int j=0; j<=cols; ++j) {
        const float *p=grid+i*stride+13*j, *q=p+stride;
        if (!(p[12]+p[25]+q[12]+q[25]>0.f)) continue;
        for (int dy=0; dy<step; ++dy) {
            int y=(i-1)*step+step/2+dy;
            if (y<0 || y>=h) continue;
            float fy=(dy+(step%2 ? 0.f : .5f))/step;
            for (int dx=0; dx<step; ++dx) {
                int x=(j-1)*step+step/2+dx;
                if (x<0 || x>=w) continue;
                int index=y*w+x, k=3*index;
                if (mask[index]<5 || mask[index]>250) continue;
                float b=mask[index]/255.f, a=1-b;
                if (b*bg+a*fg<=1.f/255.f) continue;
                float fx=(dx+(step%2 ? 0.f : .5f))/step, v[13];
                for (int t=0; t<13; t++)
                    v[t]=(p[t]*(1-fx)+p[t+13]*fx)*(1-fy)+(q[t]*(1-fx)+q[t+13]*fx)*fy;
                if (v[12]<=0.f) continue;
                float scale=1.f/fmaxf(1e-6f,v[12]), residual=0, delta[3];
                int safe=1;
                for (int c=0; c<3; c++) {
                    float d=src[k+c]-(v[c]*scale*b+v[c+3]*scale*a);
                    residual+=d*d;
                    float candidate=src[k+c]+v[c+6]*scale*b+v[c+9]*scale*a;
                    safe &= dst[k+c]>0 && dst[k+c]<255 && candidate>=0 && candidate<=255;
                    delta[c]=fminf(12,fmaxf(-12,candidate-dst[k+c]));
                }
                if (!safe || residual>=400.f) continue;
                evaluated++;
                float trust=unit(v[12])*(1-residual/400.f);
                int different=0;
                for (int c=0; c<3; c++) {
                    int shift=(int)nearbyintf(delta[c]*trust);
                    dst[k+c]=(uint8_t)(dst[k+c]+shift);
                    different |= shift!=0;
                }
                changed+=different;
            }
        }
    }
    counts[0]=evaluated;
    counts[1]=changed;
}
