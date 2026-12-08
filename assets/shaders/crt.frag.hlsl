// CRT pass 4 (composite): rebuilds the picture at screen resolution from the low-res signal.
// Each signal line is drawn as a Gaussian electron beam (unit energy, so average brightness is
// kept) whose width grows with brightness: dark areas show scanline gaps, bright areas bloom over
// them. Red and blue beams are slightly misconverged (more at the edges). Then aperture grille,
// glass halation (glow), hum bar, flicker, vignette, curvature and rounded glass. Glitches shift
// whole scanlines sideways; they are scheduled on the CPU by CRTEffect.

#include "common.hlsli"

Texture2D<float4> signal_tex : register(t0, space2);
SamplerState signal_smp : register(s0, space2);
Texture2D<float4> glow_tex : register(t1, space2);
SamplerState glow_smp : register(s1, space2);

cbuffer CRT : register(b0, space3)
{
    float4 screen;    // xy: output size in px, z: time in seconds, w: output px per scanline
    float4 signal;    // xy: signal size (px, lines), zw: 1 / signal size
    float4 shape;     // x: curvature, y: corner radius (x screen height), z: vignette, w: hum bar
    float4 beam;      // x: beam sigma in lines when dark, y: when bright, z: brightness, w: mask
    float4 color;     // xy: misconvergence at centre / edges (signal px), z: glow, w: flicker
    float4 band;      // big glitch: x centre (uv.y), y half-height (uv), z intensity, w seed
    float4 wobble;    // sync wobble: x amplitude (signal px), y lines per wave, z phase
    float4 micro[4];  // x centre line, y half-height (lines), z shift (signal px), w seed (0 = off)
};

static const float TAU = 6.2831853;

float2 barrel(float2 uv, float k)
{
    float2 c = uv * 2.0 - 1.0;
    c *= 1.0 + k * dot(c, c);  // push the edges outwards
    return c * 0.5 + 0.5;
}

// 1 inside the rounded glass, 0 outside, with a one-pixel soft edge. p and radius in pixels.
float glass(float2 p, float radius)
{
    float2 half_size = 0.5 * screen.xy;
    float2 q = abs(p - half_size) - (half_size - radius);
    float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - radius;
    return saturate(0.5 - d);
}

// Big glitch band weight (0 outside) at screen height y (uv).
float band_weight(float y)
{
    float d = (y - band.x) / max(band.y, 1e-4);
    return band.z * saturate(1.0 - d * d);
}

// Sideways displacement of a whole scanline (signal px) and its brightness change.
float line_shift(float row, out float boost)
{
    float b = band_weight((row + 0.5) * signal.w);
    float shift = b * ((hash11(row + band.w * 101.0) - 0.5) * 16.0
                       + sin(row * 0.9 + screen.z * 40.0) * 2.0);
    boost = b * 0.06;
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        float4 m = micro[i];
        float inside = step(abs(row - m.x), m.y + 0.5) * step(0.5, m.w);
        float jag = 0.3 + 0.7 * hash11(row * 1.37 + m.w);  // ragged, not a clean block
        shift += inside * m.z * jag;
        boost += inside * 0.06 * (hash11(m.w * 3.1) - 0.3);
    }
    shift += wobble.x * sin(row / wobble.y * TAU + wobble.z);
    return shift;
}

// One scanline at signal x through a Gaussian beam spot (sigma ~0.45 signal px). Red and blue are
// weighted around points `conv` px to either side: misconvergence fringes on edges.
float3 scanline_color(float row, float x, float conv)
{
    float v = (row + 0.5) * signal.w;
    float base = floor(x - 0.5);
    float3 sum = 0.0;
    float3 weight_sum = 0.0;
    [unroll]
    for (int i = -1; i <= 2; ++i)
    {
        float tx = base + i + 0.5;  // texel centre: the linear sampler returns the exact texel
        float3 texel = signal_tex.SampleLevel(signal_smp, float2(tx * signal.z, v), 0.0).rgb;
        float d = tx - x;
        float3 dd = float3(d + conv, d, d - conv);
        float3 w = exp(-2.5 * dd * dd);
        sum += w * texel;
        weight_sum += w;
    }
    return sum / weight_sum;
}

float4 main(PSInput input) : SV_Target0
{
    float2 uv = barrel(input.uv, shape.x);
    float inside = glass(uv * screen.xy, shape.y * screen.y);
    if (inside <= 0.0)
    {
        return float4(0.0, 0.0, 0.0, 1.0);
    }

    float2 s = uv * signal.xy;  // signal space: x in signal px, y in lines
    float line0 = floor(s.y);
    float edge = abs(uv.x * 2.0 - 1.0);
    float conv = lerp(color.x, color.y, edge * edge);
    float footprint = 1.0 / max(screen.w, 1e-3);  // one output pixel, in lines
    float aa = footprint * footprint / 12.0;     // box-filter variance: anti-aliases the beams

    float3 c = 0.0;
    float3 flat_color = 0.0;
    [unroll]
    for (int k = -1; k <= 1; ++k)
    {
        float row = line0 + k;
        if (row < 0.0 || row >= signal.y)
        {
            continue;
        }
        float boost;
        float shift = line_shift(row, boost);
        float x = s.x - shift;
        float3 lc = scanline_color(row, x, conv) * (1.0 + boost);
        // Inside the big band: horizontal noise streaks riding on the scanline.
        float noise = hash12(float2(row * 3.1, floor(x / 5.0)) + frac(screen.z * 7.0) * 100.0);
        lc += band_weight((row + 0.5) * signal.w) * (0.02 + 0.3 * step(0.92, noise));
        if (k == 0)
        {
            flat_color = lc;
        }
        float3 sigma = lerp(beam.xxx, beam.yyy, sqrt(saturate(lc)));
        float3 variance = sigma * sigma + aa;
        float dy = s.y - (row + 0.5);
        c += lc * exp(-0.5 * dy * dy / variance) * rsqrt(TAU * variance);  // unit energy
    }
    // Under ~2 output px per line the beams cannot be resolved: fall back to flat lines.
    c = lerp(flat_color, c, smoothstep(1.5, 2.5, screen.w));

    // Aperture grille: one output-pixel stripe per colour, brightness-compensated; faded out
    // when the screen is too small for it.
    float m = beam.w * smoothstep(1.5, 3.0, screen.x * signal.z);
    float column = fmod(floor(input.uv.x * screen.x), 3.0);
    float3 stripe = float3(column == 0.0, column == 1.0, column == 2.0);
    c *= lerp(1.0 - m, 1.0, stripe) / (1.0 - m * 2.0 / 3.0);
    c *= beam.z;

    // Halation: light scattered in the glass around bright areas (squared: brights dominate).
    float3 g = glow_tex.SampleLevel(glow_smp, uv, 0.0).rgb;
    c += color.z * g * g;

    // Hum bar slowly rolling down; 60 Hz flicker; vignette.
    float hd = uv.y - frac(screen.z * 0.07);
    hd -= round(hd);
    c *= 1.0 + shape.w * exp(-hd * hd * 60.0);
    c *= 1.0 + color.w * (hash11(floor(screen.z * 60.0)) - 0.5) * 2.0;
    float2 v = uv * (1.0 - uv);
    c *= pow(saturate(v.x * v.y * 16.0), shape.z);

    return float4(saturate(linear_to_srgb(c * inside)), 1.0);
}
