// CRT (display-referred input, runs after tonemap): barrel curvature, scanlines with brightness
// compensation, rolling hum bar, vignette, and an occasional glitch band rolling top to bottom
// (horizontal tearing, RGB split, sparkle). The glitch is scheduled on the CPU by CRTEffect.

Texture2D<float4> scene_tex : register(t0, space2);
SamplerState scene_smp : register(s0, space2);

cbuffer CRT : register(b0, space3)
{
    float4 screen;  // xy: output size in pixels, z: time in seconds, w: scanline count
    float4 params;  // x: curvature, y: scanline strength, z: vignette strength, w: hum bar strength
    float4 glitch;  // x: band centre (uv.y, 0 = top), y: band half-height, z: intensity, w: seed
};

struct PSInput
{
    [[vk::location(0)]] float2 uv : TEXCOORD0;
};

float hash11(float n)
{
    return frac(sin(n * 12.9898 + 78.233) * 43758.5453);
}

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

    // Glitch band: 1 at its centre, 0 outside.
    float d = (uv.y - glitch.x) / max(glitch.y, 1e-4);
    float band = glitch.z * saturate(1.0 - d * d);
    float line_index = floor(uv.y * screen.w);
    float tear = (hash11(line_index + glitch.w * 101.0) - 0.5) * 0.05
               + sin(uv.y * 90.0 + screen.z * 30.0) * 0.008;
    float2 guv = float2(uv.x + tear * band, uv.y);
    float split = 0.006 * band;

    float3 color;
    color.r = scene_tex.Sample(scene_smp, guv + float2(split, 0.0)).r;
    color.g = scene_tex.Sample(scene_smp, guv).g;
    color.b = scene_tex.Sample(scene_smp, guv - float2(split, 0.0)).b;

    // Scanlines, normalized so their average brightness is 1: they darken the gaps only.
    float s = saturate(params.y * (1.0 + band));
    float scan = 0.5 + 0.5 * cos(6.2831853 * uv.y * screen.w);
    color *= (1.0 - s + s * scan) / (1.0 - 0.5 * s);

    // Hum bar: a soft brighter band slowly rolling down the screen.
    float hd = uv.y - frac(screen.z * 0.07);
    hd -= round(hd);
    color *= 1.0 + params.w * exp(-hd * hd * 60.0);

    // Glitch glow and sparse sparkle inside the band.
    float sparkle = hash11(line_index * 3.1 + floor(uv.x * screen.x / 3.0) * 0.37 + screen.z * 60.0);
    color += band * (0.05 + 0.25 * step(0.93, sparkle));

    float2 v = uv * (1.0 - uv);
    color *= pow(saturate(v.x * v.y * 16.0), params.z);
    return float4(saturate(color), 1.0);
}
