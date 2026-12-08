// Chromatic aberration pulse: red and blue are pulled apart radially from the centre, more
// towards the edges (a lens that cannot focus every colour at once). Each channel averages three
// taps so the split smears rather than ghosting.

#include "common.hlsli"

Texture2D<float4> src_tex : register(t0, space2);
SamplerState src_smp : register(s0, space2);

cbuffer Aberration : register(b0, space3)
{
    float4 params;  // x: strength (uv at the edge), yz: centre (uv), w: aspect (w / h)
};

float4 main(PSInput input) : SV_Target0
{
    float2 uv = input.uv;
    float2 d = uv - params.yz;
    float2 offset = d * params.x * length(d * float2(params.w, 1.0));
    float3 c;
    c.g = src_tex.SampleLevel(src_smp, uv, 0.0).g;
    float r = 0.0;
    float b = 0.0;
    [unroll]
    for (int i = 1; i <= 3; ++i)
    {
        float k = float(i) / 3.0;
        r += src_tex.SampleLevel(src_smp, uv + offset * k, 0.0).r;
        b += src_tex.SampleLevel(src_smp, uv - offset * k, 0.0).b;
    }
    c.r = r / 3.0;
    c.b = b / 3.0;
    return float4(c, 1.0);
}
