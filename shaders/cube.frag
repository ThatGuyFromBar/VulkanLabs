#version 450

layout(location = 0) in vec3 vWorldPos;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vUV;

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

layout(binding = 1) uniform sampler2D texSampler;
layout(binding = 2) uniform sampler2DShadow shadowMap;

layout(push_constant) uniform Push {
    mat4 lightMVP;
    float depthBias;
} pc;

layout(location = 0) out vec4 outColor;

float computeShadow(vec3 worldPos, float bias) {
    vec4 lightSpace = pc.lightMVP * vec4(worldPos, 1.0);
    vec3 proj = lightSpace.xyz / lightSpace.w;
    proj.xy = proj.xy * 0.5 + 0.5; // [-1,1] -> [0,1]

    // Вне зоны покрытия света — считаем освещенным (не затеняем)
    if (proj.x < 0.0 || proj.x > 1.0 ||
        proj.y < 0.0 || proj.y > 1.0 ||
        proj.z < 0.0 || proj.z > 1.0) {
        return 1.0; // Было 0.0
    }
    // Применяем bias к глубине (Z) перед сравнением
    return texture(shadowMap, vec3(proj.xy, proj.z - bias));
}

void main() {
    vec3 N = normalize(vNormal);
    vec3 L = normalize(-ubo.lightDir.xyz); // направление НА свет
    vec3 V = normalize(ubo.cameraPos.xyz - vWorldPos);
    vec3 H = normalize(L + V);

    vec3 albedo = texture(texSampler, vUV).rgb;

    // Диффузная и спекулярная компоненты
    float diff = max(dot(N, L), 0.0);
    vec3 diffuse = ubo.lightColor.rgb * diff * albedo;

    float spec = pow(max(dot(N, H), 0.0), ubo.shininess);
    vec3 specular = ubo.specularColor.rgb * spec;

    vec3 ambient = ubo.ambientLight.rgb * albedo;

    // Тень
    float lit = computeShadow(vWorldPos, pc.depthBias);

    vec3 color = ambient + lit * (diffuse + specular);
    outColor = vec4(color, 1.0);
}