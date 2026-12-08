// Outlines (see outline.vert): a flat, nearly black rim, with a trace of the instance's own
// colour so it still reads as part of the object against black space.

struct PSInput
{
    [[vk::location(0)]] float3 color : TEXCOORD0;
};

float4 main(PSInput input) : SV_Target0
{
    return float4(input.color, 1.0);
}
