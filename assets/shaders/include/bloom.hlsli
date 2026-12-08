// Shared by the bloom passes: the Bloom uniform block (one block for every pass) and sampling.
#ifndef BLOOM_HLSLI
#define BLOOM_HLSLI

#include "common.hlsli"

cbuffer Bloom : register(b0, space3)
{
    float4 params;  // x: threshold, y: knee, z: intensity, w: scatter (upsample blend)
};

float luma(float3 c)
{
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float2 texel_size(Texture2D<float4> tex)
{
    float w;
    float h;
    tex.GetDimensions(w, h);
    return 1.0 / float2(w, h);
}

// 9-tap tent (3x3 bilinear taps, weights 1-2-1) of a smaller texture: smooth upsampling.
float3 tent(Texture2D<float4> tex, SamplerState smp, float2 uv)
{
    float2 t = texel_size(tex);
    float3 c = tex.SampleLevel(smp, uv, 0.0).rgb * 4.0;
    c += tex.SampleLevel(smp, uv + float2(-t.x, 0.0), 0.0).rgb * 2.0;
    c += tex.SampleLevel(smp, uv + float2(t.x, 0.0), 0.0).rgb * 2.0;
    c += tex.SampleLevel(smp, uv + float2(0.0, -t.y), 0.0).rgb * 2.0;
    c += tex.SampleLevel(smp, uv + float2(0.0, t.y), 0.0).rgb * 2.0;
    c += tex.SampleLevel(smp, uv + float2(-t.x, -t.y), 0.0).rgb;
    c += tex.SampleLevel(smp, uv + float2(t.x, -t.y), 0.0).rgb;
    c += tex.SampleLevel(smp, uv + float2(-t.x, t.y), 0.0).rgb;
    c += tex.SampleLevel(smp, uv + float2(t.x, t.y), 0.0).rgb;
    return c / 16.0;
}

#endif
