// Lit instanced meshes (voxel models, bullets, cubes). Per vertex: position, normal, linear colour
// with baked AO, emission (render/mesh.py). Per instance (render/instance.py): position + scale,
// yaw/pitch/roll + hit flash, tint + extra emission. Rotation: roll about +y (the model's nose),
// then pitch about x, then yaw about z.

cbuffer Frame : register(b0, space1)
{
    row_major float4x4 view_proj;  // clip = mul(view_proj, world)
};

struct VSInput
{
    [[vk::location(0)]] float3 position : TEXCOORD0;
    [[vk::location(1)]] float3 normal : TEXCOORD1;
    [[vk::location(2)]] float4 color_ao : TEXCOORD2;      // linear rgb, baked AO
    [[vk::location(3)]] float2 emission : TEXCOORD3;      // x: emission, y: unused
    [[vk::location(4)]] float4 pos_scale : TEXCOORD4;     // world xyz, world units per model unit
    [[vk::location(5)]] float4 rot_flash : TEXCOORD5;     // yaw, pitch, roll (radians), flash
    [[vk::location(6)]] float4 tint_emission : TEXCOORD6; // rgb tint, added emission
};

struct VSOutput
{
    float4 position : SV_Position;
    [[vk::location(0)]] float3 world_pos : TEXCOORD0;
    [[vk::location(1)]] float3 normal : TEXCOORD1;
    [[vk::location(2)]] float4 albedo_ao : TEXCOORD2;
    [[vk::location(3)]] float2 emission_flash : TEXCOORD3;
};

float3x3 rotation(float3 ypr)
{
    float cy = cos(ypr.x), sy = sin(ypr.x);
    float cp = cos(ypr.y), sp = sin(ypr.y);
    float cr = cos(ypr.z), sr = sin(ypr.z);
    float3x3 yaw = float3x3(cy, -sy, 0.0, sy, cy, 0.0, 0.0, 0.0, 1.0);
    float3x3 pitch = float3x3(1.0, 0.0, 0.0, 0.0, cp, -sp, 0.0, sp, cp);
    float3x3 roll = float3x3(cr, 0.0, sr, 0.0, 1.0, 0.0, -sr, 0.0, cr);
    return mul(yaw, mul(pitch, roll));
}

VSOutput main(VSInput input)
{
    float3x3 r = rotation(input.rot_flash.xyz);
    float3 world = mul(r, input.position * input.pos_scale.w) + input.pos_scale.xyz;

    VSOutput output;
    output.position = mul(view_proj, float4(world, 1.0));
    output.world_pos = world;
    output.normal = mul(r, input.normal);
    output.albedo_ao = float4(input.color_ao.rgb * input.tint_emission.rgb, input.color_ao.a);
    output.emission_flash = float2(input.emission.x + input.tint_emission.w, input.rot_flash.w);
    return output;
}
