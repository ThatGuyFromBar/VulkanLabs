#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

layout(binding = 0) uniform UniformBufferObject {
    mat4 mvp;
    mat4 model;
    vec4 ambientLight;
    vec4 lightColor;
    vec4 lightDir;
    vec4 cameraPos;
    vec4 specularColor;
    mat4 lightMVP;
    float shininess;
} ubo;

layout(push_constant) uniform Push {
    mat4 lightMVP;
} pc;

layout(location = 0) out vec3 vWorldPos;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec2 vUV;

void main() {
    vec4 world = ubo.model * vec4(inPos, 1.0);
    vWorldPos = world.xyz;
    vNormal   = mat3(ubo.model) * inNormal;
    vUV       = inUV;
    gl_Position = ubo.mvp * vec4(inPos, 1.0);
}