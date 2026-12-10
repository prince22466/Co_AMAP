// Each CUDA block relaxes one packing using a fixed conservative neighbor list.

struct Axis { float x, y; };
struct alignas(16) Values { float x, y, z, w; };

__device__ float sign_of(float value) {
    return (value > 0.0f) - (value < 0.0f);
}

__device__ float clamp_to(float value, float lo, float hi) {
    return fminf(hi, fmaxf(lo, value));
}

__device__ float update(float value, float gradient, float anchor, float radius,
                        float rate, float& moment, float& variance) {
    moment = 0.90f * moment + 0.10f * gradient;
    variance = 0.995f * variance + 0.005f * gradient * gradient;
    float step = clamp_to(rate * moment / (sqrtf(variance) + 1e-6f), -0.036f, 0.036f);
    return clamp_to(value - step, anchor - radius, anchor + radius);
}

extern "C" __global__ void relax(Values* positions, const Values* references,
                                  Values* moment, Values* variance, const int* neighbors,
                                  const float* boxes, int n, int stride, int iterations, float margin,
                                  float rate, float trust) {
    extern __shared__ Values scratch[];
    Values* current = scratch;
    Values* next = scratch + n;
    Axis* axes = reinterpret_cast<Axis*>(scratch + 2*n);
    const int prefix = blockIdx.x * n;
    const float box = boxes[blockIdx.x];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        current[i] = positions[prefix + i];
    }
    __syncthreads();

    for (int iteration = 0; iteration < iterations; ++iteration) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            axes[i] = {cosf(current[i].z), sinf(current[i].z)};
        }
        __syncthreads();

        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const int id = prefix + i;
            const Values tile = current[i];
            const Axis a = axes[i];
            const float half = 0.5f * (fabsf(a.x) + fabsf(a.y));
            const float derivative = 0.5f * (-sign_of(a.x)*a.y + sign_of(a.y)*a.x);
            const float left = fmaxf(0.0f, half-tile.x), bottom = fmaxf(0.0f, half-tile.y);
            const float right = fmaxf(0.0f, tile.x+half-box), top = fmaxf(0.0f, tile.y+half-box);
            float gx = 2.0f * (right-left), gy = 2.0f * (top-bottom);
            float ga = 2.0f * (left+right+bottom+top) * derivative;

            for (int k = 0; k < stride; ++k) {
                const int j = neighbors[id * stride + k];
                if (j < 0) {
                    break;
                }
                const float dx = current[j].x - tile.x, dy = current[j].y - tile.y;
                const Axis b = axes[j];
                const float other = 0.5f * (fabsf(b.x) + fabsf(b.y));
                if (fmaxf(fabsf(dx), fabsf(dy)) > half + other + fmaxf(margin, 0.0f)) {
                    continue;
                }
                const Axis directions[] = {a, {-a.y,a.x}, b, {-b.y,b.x}};
                float projection = dx*a.x + dy*a.y;
                int axis = 0;
                #pragma unroll
                for (int candidate = 1; candidate < 4; ++candidate) {
                    const float component = dx*directions[candidate].x + dy*directions[candidate].y;
                    if (fabsf(component) > fabsf(projection)) {
                        projection = component;
                        axis = candidate;
                    }
                }
                const float c = a.x*b.x + a.y*b.y, s = a.x*b.y - a.y*b.x;
                const float gap = 0.5f * (1.0f + fabsf(c) + fabsf(s)) - fabsf(projection) + margin;
                if (gap > 0.0f) {
                    const float direction = projection < 0.0f ? -1.0f : 1.0f;
                    const float ax = direction * directions[axis].x, ay = direction * directions[axis].y;
                    const float slope = 0.5f * (-sign_of(c)*s + sign_of(s)*c);
                    gx += 2.0f * gap * ax;
                    gy += 2.0f * gap * ay;
                    ga += 2.0f * gap * (-slope - (axis < 2 ? -dx*ay + dy*ax : 0.0f));
                }
            }

            Values m = moment[id], v = variance[id], out = tile;
            const Values anchor = references[id];
            out.x = update(tile.x,gx,anchor.x,trust,rate,m.x,v.x);
            out.y = update(tile.y,gy,anchor.y,trust,rate,m.y,v.y);
            out.z = update(tile.z,ga,anchor.z,0.50f,0.55f*rate,m.z,v.z);
            next[i] = out;
            moment[id] = m;
            variance[id] = v;
        }
        __syncthreads();
        Values* previous = current;
        current = next;
        next = previous;
    }

    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        positions[prefix + i] = current[i];
    }
}
