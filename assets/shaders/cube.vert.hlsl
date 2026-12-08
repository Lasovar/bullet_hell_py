// Instanced voxel cube (M0 spike). One draw for every cube.
// Slot 0 (per vertex): position, normal. Slot 1 (per instance): pos.xyz + scale, color.rgb + spin.
// Lighting is per vertex: faces are flat, so this is exact and keeps the fragment shader trivial.

cbuffer Frame : register(b0, space1)
{
    row_major float4x4 view_proj;  // built in NumPy as clip = M @ v
    float4 light;                  // xyz: unit direction towards the light, w: ambient
};

struct VSInput
{
    [[vk::location(0)]] float3 position : TEXCOORD0;
    [[vk::location(1)]] float3 normal : TEXCOORD1;
    [[vk::location(2)]] float4 pos_scale : TEXCOORD2;
    [[vk::location(3)]] float4 color_spin : TEXCOORD3;
};

struct VSOutput
{
    float4 clip : SV_Position;
    [[vk::location(0)]] float3 color : TEXCOORD0;
};

float3 spin(float3 v, float s, float c, float s2, float c2)
{
    v = float3(c * v.x - s * v.y, s * v.x + c * v.y, v.z);      // about world up (z)
    return float3(v.x, c2 * v.y - s2 * v.z, s2 * v.y + c2 * v.z); // then about x
}

VSOutput main(VSInput input)
{
    float s, c, s2, c2;
    sincos(input.color_spin.w, s, c);
    sincos(input.color_spin.w * 0.61, s2, c2);

    float3 world = spin(input.position, s, c, s2, c2) * input.pos_scale.w + input.pos_scale.xyz;
    float3 n = spin(input.normal, s, c, s2, c2);
    float lit = light.w + (1.0 - light.w) * saturate(dot(n, light.xyz));

    VSOutput output;
    output.clip = mul(view_proj, float4(world, 1.0));
    output.color = input.color_spin.rgb * lit;
    return output;
}
