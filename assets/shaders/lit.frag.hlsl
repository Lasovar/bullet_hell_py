// Lit instanced meshes, per pixel: sun (wrapped by AO), sky/ground hemisphere ambient x AO,
// up to 4 point lights, a rim light that keeps silhouettes readable against space, unlit
// emission (white-hot when strong), and the hit flash. Output is linear HDR (the tonemap pass
// maps it to the display).
// Clipped draws discard fragments outside a world-space rect (the playfield edge).

cbuffer Lighting : register(b0, space3)
{
    float4 sun_dir;    // xyz: unit direction towards the sun
    float4 sun_color;  // rgb
    float4 sky;        // rgb: ambient from above
    float4 ground;     // rgb: ambient from below
    float4 eye;        // xyz: camera position, w: rim strength
    float4 rim_color;  // rgb
    float4 lights[8];  // per point light: (position, radius), (colour, intensity)
    float4 counts;     // x: point lights in use
};

cbuffer Clip : register(b1, space3)
{
    float4 clip_rect;  // world xy (min, max); min > max disables clipping
};

static const float HEAT_START = 1.2;  // emission where glow starts to whiten
static const float HEAT_RANGE = 1.4;  // emission over which it reaches HEAT_MAX
static const float HEAT_MAX = 0.85;   // the hottest glow keeps a little of its colour

struct PSInput
{
    [[vk::location(0)]] float3 world_pos : TEXCOORD0;
    [[vk::location(1)]] float3 normal : TEXCOORD1;
    [[vk::location(2)]] float4 albedo_ao : TEXCOORD2;
    [[vk::location(3)]] float2 emission_flash : TEXCOORD3;
};

float4 main(PSInput input) : SV_Target0
{
    float2 p = input.world_pos.xy;
    if (clip_rect.x <= clip_rect.z && (any(p < clip_rect.xy) || any(p > clip_rect.zw)))
        discard;

    float3 n = normalize(input.normal);
    float3 albedo = input.albedo_ao.rgb;
    float ao = input.albedo_ao.a;

    float3 light = lerp(ground.rgb, sky.rgb, n.z * 0.5 + 0.5) * ao;
    light += sun_color.rgb * saturate(dot(n, sun_dir.xyz)) * lerp(0.5, 1.0, ao);
    [unroll]
    for (int i = 0; i < 4; ++i)
    {
        if (i < (int)counts.x)
        {
            float4 pos_radius = lights[2 * i];
            float4 color_intensity = lights[2 * i + 1];
            float3 to_light = pos_radius.xyz - input.world_pos;
            float dist = length(to_light);
            float falloff = saturate(1.0 - dist / pos_radius.w);
            float facing = saturate(dot(n, to_light / max(dist, 1e-4)) * 0.8 + 0.2);
            light += color_intensity.rgb * color_intensity.w * falloff * falloff * facing;
        }
    }

    float3 c = albedo * light;
    float e = input.emission_flash.x;
    // Rim light on unlit surfaces only: what glows needs no help, and thin glowing things (the
    // player's shots) would turn pale with it.
    float3 view = normalize(eye.xyz - input.world_pos);
    float facing = saturate(dot(n, view));
    float rim = pow(1.0 - facing, 3.0) * ao * saturate(1.0 - e);
    c += rim_color.rgb * eye.w * rim;
    // Glow, white-hot when strong: past HEAT_START the emitted colour runs towards white (at the
    // brightness of its strongest channel) on the faces turned to the camera, while the faces
    // turned away keep the colour. A bullet reads as a white core in a coloured ring, hot light
    // no coloured backdrop can match; sparks and flames burn white at the centre too.
    float core = smoothstep(0.55, 0.9, facing);
    float heat = saturate((e - HEAT_START) / HEAT_RANGE) * HEAT_MAX * core;
    float peak = max(albedo.r, max(albedo.g, albedo.b));
    c += lerp(albedo, peak.xxx, heat) * e;
    c = lerp(c, float3(1.6, 1.6, 1.6), saturate(input.emission_flash.y));
    return float4(c, 1.0);
}
