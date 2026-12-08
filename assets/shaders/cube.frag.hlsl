// Instanced voxel cube (M0 spike): writes lit HDR color into the RGBA16F scene target.

struct PSInput
{
    [[vk::location(0)]] float3 color : TEXCOORD0;
};

float4 main(PSInput input) : SV_Target0
{
    return float4(input.color, 1.0);
}
