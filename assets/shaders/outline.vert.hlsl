// Outlines (inverted hull): the same instanced mesh as lit.vert, pushed out from the model's
// centre by a fixed width in world units, drawn with front faces culled. Only the hull's back
// faces show, as a dark rim around the silhouette, which keeps bullets and enemies readable on
// any backdrop. Pushing along the direction from the centre (not along the flat voxel normals)
// keeps the hull closed at every edge and corner.

cbuffer Frame : register(b0, space1)
{
    row_major float4x4 view_proj;  // clip = mul(view_proj, world)
};

cbuffer Outline : register(b1, space1)
{
    float4 outline;  // x: width (world units), y: how much of the instance's tint shows (0..1)
};

struct VSInput
{
    [[vk::location(0)]] float3 position : TEXCOORD0;
    [[vk::location(1)]] float3 normal : TEXCOORD1;
    [[vk::location(2)]] float4 color_ao : TEXCOORD2;
    [[vk::location(3)]] float2 emission : TEXCOORD3;
    [[vk::location(4)]] float4 pos_scale : TEXCOORD4;
    [[vk::location(5)]] float4 rot_flash : TEXCOORD5;
    [[vk::location(6)]] float4 tint_emission : TEXCOORD6;
};

struct VSOutput
{
    float4 position : SV_Position;
    [[vk::location(0)]] float3 color : TEXCOORD0;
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
    float3 p = input.position;
    float3 out_dir = p / max(length(p), 1e-4);
    float3 local = p * input.pos_scale.w + out_dir * outline.x;
    float3 world = mul(r, local) + input.pos_scale.xyz;

    VSOutput output;
    output.position = mul(view_proj, float4(world, 1.0));
    output.color = input.tint_emission.rgb * outline.y;
    return output;
}
