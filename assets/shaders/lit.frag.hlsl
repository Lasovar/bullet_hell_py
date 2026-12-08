// Lit instanced meshes, per pixel: sun (wrapped by AO), sky/ground hemisphere ambient x AO,
// up to 4 point lights, a rim light that keeps silhouettes readable against space, unlit
// emission, and the hit flash. Output is linear HDR (the tonemap pass maps it to the display).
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
    float3 view = normalize(eye.xyz - input.world_pos);
    c += rim_color.rgb * eye.w * pow(1.0 - saturate(dot(n, view)), 3.0) * ao;
    c += albedo * input.emission_flash.x;
    c = lerp(c, float3(1.6, 1.6, 1.6), saturate(input.emission_flash.y));
    return float4(c, 1.0);
}
