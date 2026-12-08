// Bitmap text: atlas coverage times colour, premultiplied alpha (blend ONE, ONE_MINUS_SRC_ALPHA).

Texture2D<float4> font_tex : register(t0, space2);
SamplerState font_smp : register(s0, space2);

struct PSInput
{
    [[vk::location(0)]] float2 uv : TEXCOORD0;
    [[vk::location(1)]] float4 color : TEXCOORD1;
};

float4 main(PSInput input) : SV_Target0
{
    float a = font_tex.Sample(font_smp, input.uv).r * input.color.a;
    return float4(input.color.rgb * a, a);
}
