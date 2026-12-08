// Bloom pass 1 (half resolution): bright-pass. Four bilinear taps cover a 4x4 block of the scene,
// each weighted by 1 / (1 + luma) (Karis average), so one very bright pixel cannot flicker as it
// moves (bullets are many small bright spots). Then a soft threshold keeps what is brighter than
// `threshold`, easing in over `knee`.

#include "bloom.hlsli"

Texture2D<float4> src_tex : register(t0, space2);
SamplerState src_smp : register(s0, space2);

float4 main(PSInput input) : SV_Target0
{
    float2 t = texel_size(src_tex);
    float3 a = src_tex.SampleLevel(src_smp, input.uv + float2(-t.x, -t.y), 0.0).rgb;
    float3 b = src_tex.SampleLevel(src_smp, input.uv + float2(t.x, -t.y), 0.0).rgb;
    float3 c = src_tex.SampleLevel(src_smp, input.uv + float2(-t.x, t.y), 0.0).rgb;
    float3 d = src_tex.SampleLevel(src_smp, input.uv + float2(t.x, t.y), 0.0).rgb;
    float wa = 1.0 / (1.0 + luma(a));
    float wb = 1.0 / (1.0 + luma(b));
    float wc = 1.0 / (1.0 + luma(c));
    float wd = 1.0 / (1.0 + luma(d));
    float3 color = max((a * wa + b * wb + c * wc + d * wd) / (wa + wb + wc + wd), 0.0);

    float peak = max(color.r, max(color.g, color.b));
    float knee = max(params.y, 1e-4);
    float soft = clamp(peak - params.x + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee);
    float keep = max(soft, peak - params.x) / max(peak, 1e-4);
    return float4(color * keep, 1.0);
}
