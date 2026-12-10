// One work group relaxes one packing, with a conservative fixed neighbor list.

__kernel void relax(
    __global float4 *positions,
    __global const float4 *references,
    __global float4 *moment,
    __global float4 *variance,
    __global const int *neighbors,
    const int n,
    const int stride,
    const int iterations,
    const float box,
    const float margin,
    const float rate,
    const float trust,
    __local float4 *current,
    __local float4 *next,
    __local float2 *axes
) {
    const int chain = get_group_id(0);
    const int thread = get_local_id(0);
    const int block = get_local_size(0);
    const int prefix = chain * n;
    for (int i = thread; i < n; i += block) {
        current[i] = positions[prefix + i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int iteration = 0; iteration < iterations; ++iteration) {
        for (int i = thread; i < n; i += block) {
            const float a = current[i].z;
            axes[i] = (float2)(native_cos(a), native_sin(a));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = thread; i < n; i += block) {
            const int id = prefix + i;
            const float4 pi = current[i];
            const float2 a = axes[i];
            const float extent = (fabs(a.x) + fabs(a.y)) * 0.5f;
            const float extent_derivative = (-sign(a.x) * a.y + sign(a.y) * a.x) * 0.5f;
            const float2 below = fmax((float2)(extent) - pi.xy, (float2)(0.0f));
            const float2 above = fmax(pi.xy + (float2)(extent - box), (float2)(0.0f));
            float2 move = 2.0f * (above - below);
            float turn = 2.0f * (above.x + above.y + below.x + below.y) * extent_derivative;
            const float2 ar = (float2)(-a.y, a.x);
            for (int k = 0; k < stride; ++k) {
                const int j = neighbors[id * stride + k];
                if (j < 0) {
                    break;
                }
                const float2 d = current[j].xy - pi.xy;
                const float2 b = axes[j];
                const float other_extent = (fabs(b.x) + fabs(b.y)) * 0.5f;
                if (fmax(fabs(d.x), fabs(d.y)) > extent + other_extent + fmax(margin, 0.0f)) {
                    continue;
                }
                const float2 br = (float2)(-b.y, b.x);
                const float4 project = (float4)(dot(d, a), dot(d, ar), dot(d, b), dot(d, br));
                const float4 magnitude = fabs(project);
                float projection = project.x;
                float2 direction = a;
                int rotates = 1;
                if (magnitude.y > fabs(projection)) {
                    projection = project.y;
                    direction = ar;
                }
                if (magnitude.z > fabs(projection)) {
                    projection = project.z;
                    direction = b;
                    rotates = 0;
                }
                if (magnitude.w > fabs(projection)) {
                    projection = project.w;
                    direction = br;
                    rotates = 0;
                }
                const float c = dot(a, b);
                const float s = a.x * b.y - a.y * b.x;
                const float violation = (1.0f + fabs(c) + fabs(s)) * 0.5f
                                      - fabs(projection) + margin;
                if (violation > 0) {
                    const float support_derivative = (-sign(c)*s + sign(s)*c) * 0.5f;
                    const float2 axis = direction * (projection < 0.0f ? -1.0f : 1.0f);
                    move += 2.0f * violation * axis;
                    turn += 2.0f * violation * (-support_derivative
                            - (rotates ? dot(d, (float2)(-axis.y, axis.x)) : 0.0f));
                }
            }
            const float4 gradient = (float4)(move.x, move.y, turn, 0.0f);
            const float4 mean = 0.90f * moment[id] + 0.10f * gradient;
            const float4 spread = 0.995f * variance[id] + 0.005f * gradient * gradient;
            const float4 gain = (float4)(rate, rate, rate * 0.55f, 0.0f);
            const float4 delta = clamp(gain * mean / (sqrt(spread) + 1e-6f), -0.036f, 0.036f);
            const float4 anchor = references[id];
            const float4 radius = (float4)(trust, trust, 0.50f, 0.0f);
            next[i] = clamp(pi - delta, anchor - radius, anchor + radius);
            moment[id] = mean;
            variance[id] = spread;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int i = thread; i < n; i += block) {
            current[i] = next[i];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = thread; i < n; i += block) {
        positions[prefix + i] = current[i];
    }
}
