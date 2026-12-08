// Simple CRT post pass (M0 spike): HDR scene -> tonemap -> curvature, scanlines, vignette.

Texture2D<float4> scene_tex : register(t0, space2);
SamplerState scene_smp : register(s0, space2);

cbuffer CRT : register(b0, space3)
{
    float4 screen;  // xy: output size in pixels, z: time in seconds, w: scanline count
    float4 params;  // x: curvature, y: scanline strength, z: vignette strength, w: exposure
};

struct PSInput
{
    [[vk::location(0)]] float2 uv : TEXCOORD0;
};

float2 curve(float2 uv, float k)
{
    float2 c = uv * 2.0 - 1.0;
    c *= 1.0 + k * dot(c, c);  // barrel: push the edges outwards
    return c * 0.5 + 0.5;
}

float4 main(PSInput input) : SV_Target0
{
    float2 uv = curve(input.uv, params.x);
    if (any(uv < 0.0) || any(uv > 1.0))
    {
        return float4(0.0, 0.0, 0.0, 1.0);  // outside the curved glass
    }

    float3 color = scene_tex.Sample(scene_smp, uv).rgb * params.w;
    color = color / (1.0 + color);         // Reinhard
    color = pow(color, 1.0 / 2.2);         // linear -> display

    float scan = 0.5 + 0.5 * cos(6.2831853 * uv.y * screen.w);
    color *= lerp(1.0, scan, params.y);

    float2 v = uv * (1.0 - uv);
    color *= pow(saturate(v.x * v.y * 16.0), params.z);

    return float4(color, 1.0);
}
