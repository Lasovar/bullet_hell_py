// Impact blur: a short radial (zoom) blur centred on the player when they are hit. Samples move
// towards the centre, so the blur grows with distance from it.

#include "common.hlsli"

Texture2D<float4> src_tex : register(t0, space2);
SamplerState src_smp : register(s0, space2);

cbuffer HitBlur : register(b0, space3)
{
    float4 params;  // x: strength (fraction of the distance to the centre), yz: centre (uv)
};

static const int TAPS = 12;

float4 main(PSInput input) : SV_Target0
{
    float2 to_centre = params.yz - input.uv;
    float3 sum = 0.0;
    [unroll]
    for (int i = 0; i < TAPS; ++i)
    {
        float s = float(i) / float(TAPS - 1) * params.x;
        sum += src_tex.SampleLevel(src_smp, input.uv + to_centre * s, 0.0).rgb;
    }
    return float4(sum / float(TAPS), 1.0);
}
