// Tonemap (HDR scene -> display): saturation control + hue-preserving highlight shoulder + sRGB.
// Colours below the shoulder pass through untouched; brighter ones are scaled down as a whole
// (by their max channel), so saturated highlights stay saturated instead of washing to white.

Texture2D<float4> scene_tex : register(t0, space2);
SamplerState scene_smp : register(s0, space2);

cbuffer Tonemap : register(b0, space3)
{
    float4 params;  // x: exposure, y: saturation (1 = as authored), z: shoulder start, w: unused
};

struct PSInput
{
    [[vk::location(0)]] float2 uv : TEXCOORD0;
};

float3 linear_to_srgb(float3 c)
{
    float3 lo = c * 12.92;
    float3 hi = 1.055 * pow(max(c, 0.0), 1.0 / 2.4) - 0.055;
    return lerp(lo, hi, step(0.0031308, c));
}

float4 main(PSInput input) : SV_Target0
{
    float3 c = max(scene_tex.Sample(scene_smp, input.uv).rgb * params.x, 0.0);

    float luma = dot(c, float3(0.2126, 0.7152, 0.0722));
    c = max(lerp(luma.xxx, c, params.y), 0.0);

    float peak = max(c.r, max(c.g, c.b));
    float knee = params.z;
    if (peak > knee)
    {
        float mapped = knee + (1.0 - knee) * (1.0 - exp(-(peak - knee) / (1.0 - knee)));
        c *= mapped / peak;
    }
    return float4(linear_to_srgb(c), 1.0);
}
