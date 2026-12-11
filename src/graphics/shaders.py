VERTEX_SHADER_CITY = """
#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec3 aOffset;
layout (location = 3) in vec3 aScale;
layout (location = 4) in vec3 aColor;
layout (location = 5) in float aType;

uniform mat4 uView;
uniform mat4 uProjection;
uniform vec3 uQuakeCenter;
uniform float uQuakeIntensity;
uniform float uNoiseRadius;
uniform float uPWaveRadius;
uniform float uSWaveRadius;
uniform float uTime;
uniform int uUseMesh;

out vec3 vNormal;
out vec3 vFragPos;
out vec3 vColor;
out float vType;
out float vLocalWaveAmp;

void main() {
    vec3 worldPos;
    float hNorm = 0.0;
    float roofFactor = 0.0;

    if (uUseMesh == 1) {
        worldPos = aOffset;
        float relHeight = max(aScale.x, max(0.0, worldPos.y - 2.05));
        hNorm = clamp(relHeight / 10.0, 0.0, 1.0);
        // La base del edificio (relHeight ~ 0) queda anclada al suelo y la azotea oscila con flexión estructural
        roofFactor = smoothstep(0.15, 1.4, relHeight) * clamp(0.45 + relHeight / 5.5, 0.0, 2.2);
    } else {
        worldPos = aPos * aScale + aOffset;
        hNorm = clamp(aScale.y / 10.0, 0.0, 1.0);
        roofFactor = clamp((aPos.y + 0.5) * (0.45 + aScale.y / 5.0), 0.0, 2.2);
    }

    float distToQuake = length(worldPos.xz - uQuakeCenter.xz);

    // Determinar qué ondas ya llegaron a la coordenada (x, z) de esta edificación
    // Nota: La onda amarilla (uNoiseRadius) es SOLO ruido acústico precursor: NO vibra las edificaciones.
    float pArrived = (uPWaveRadius > 0.0 && distToQuake <= uPWaveRadius)
        ? (1.0 - smoothstep(uPWaveRadius - 3.5, uPWaveRadius, distToQuake)) : 0.0;
    float sArrived = (uSWaveRadius > 0.0 && distToQuake <= uSWaveRadius)
        ? (1.0 - smoothstep(uSWaveRadius - 4.0, uSWaveRadius, distToQuake)) : 0.0;

    // Atenuación natural por distancia desde la costa y modulación por intensidad sísmica
    float distAtten = clamp(1.25 - max(0.0, distToQuake - 95.0) / 145.0, 0.55, 1.25);
    float localAmp = uQuakeIntensity * distAtten * max(0.20 * pArrived, 1.00 * sArrived);
    vLocalWaveAmp = localAmp;

    // aType == 5.0 -> Helicópteros en vuelo (NUNCA vibran con el suelo)
    if (localAmp > 0.002 && aType > 0.5 && aType < 4.5 && (pArrived > 0.01 || sArrived > 0.01)) {
        // Cada manzana/edificio tiene su propia frecuencia natural según su altura
        float bldgFreq = mix(1.25, 0.78, hNorm);
        float phase = distToQuake * 0.35 + floor(worldPos.x * 0.35) * 1.9 + floor(worldPos.z * 0.35) * 1.4;
        float sway = roofFactor * localAmp;

        if (sArrived > 0.05) {
            // Onda S (Roja): remesón fuerte lateral de corte en toda la edificación
            worldPos.x += sin(uTime * 20.0 * bldgFreq + phase) * 0.52 * sway;
            worldPos.z += cos(uTime * 17.5 * bldgFreq + phase * 1.15) * 0.48 * sway;
            worldPos.y += sin(uTime * 28.0 + phase) * 0.10 * sway;
        } else if (pArrived > 0.05) {
            // Onda P (Naranja): vibración compresional de poca intensidad
            worldPos.x += sin(uTime * 45.0 + phase) * 0.085 * sway;
            worldPos.z += cos(uTime * 43.0 + phase) * 0.080 * sway;
            worldPos.y += sin(uTime * 54.0 + phase) * 0.065 * sway;
        }
    }

    vFragPos = worldPos;
    vNormal = aNormal;
    vType = aType;

    if (aType > 1.5 && aType < 2.5) {
        vec3 baseTint = mix(vec3(0.95, 0.94, 0.91), vec3(0.84, 0.89, 0.95), hNorm);
        vColor = aColor * baseTint;
    } else {
        vColor = aColor;
    }

    gl_Position = uProjection * uView * vec4(worldPos, 1.0);
}
"""

FRAGMENT_SHADER_CITY = """
#version 330 core
in vec3 vNormal;
in vec3 vFragPos;
in vec3 vColor;
in float vType;
in float vLocalWaveAmp;

uniform vec3 uLightDir;
uniform vec3 uViewPos;
uniform vec3 uQuakeCenter;
uniform float uQuakeIntensity;
uniform float uNoiseRadius;
uniform float uPWaveRadius;
uniform float uSWaveRadius;
uniform float uTsunamiRadius;
uniform float uTime;

uniform sampler2D uSatTex;
uniform int uHasSatTex;
uniform int uViewMode;
uniform vec4 uSatBounds;

uniform vec3 uSirenPositions[3];
uniform vec3 uSirenColors[3];

out vec4 FragColor;

float hash21(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

void main() {
    vec3 norm = normalize(vNormal);
    vec3 lightDir = normalize(uLightDir);
    vec3 viewDir = normalize(uViewPos - vFragPos);

    bool isNight = (uViewMode == 0);
    float diff = max(dot(norm, lightDir), 0.0);
    float ambient = isNight ? 0.24 : ((uViewMode == 2) ? 0.38 : 0.58);
    vec3 baseCol = vColor;

    vec2 satUV = vec2(
        (vFragPos.x - uSatBounds.x) / max(0.001, uSatBounds.y - uSatBounds.x),
        (vFragPos.z - uSatBounds.z) / max(0.001, uSatBounds.w - uSatBounds.z)
    );
    bool insideSat = (satUV.x >= 0.0 && satUV.x <= 1.0 && satUV.y >= 0.0 && satUV.y <= 1.0);

    if (uHasSatTex == 1 && insideSat && vType < 2.5) {
        vec3 satSample = texture(uSatTex, satUV).rgb;
        if (vType < 0.5) {
            baseCol = isNight ? mix(vec3(0.05, 0.08, 0.13), satSample * 0.40, 0.65) : satSample;
        } else if (vType < 1.5) {
            baseCol = isNight ? mix(vec3(0.05, 0.13, 0.10), satSample * 0.44, 0.60) : mix(satSample, baseCol, 0.35);
        } else if (abs(norm.y) < 0.75) {
            // Paredes verticales de edificios GIS: sin textura satelital estirada
            baseCol = isNight ? vec3(0.04, 0.06, 0.10) : vec3(0.18, 0.24, 0.32);
        } else {
            // Azoteas de edificios GIS
            baseCol = isNight ? vec3(0.05, 0.07, 0.11) : vec3(0.24, 0.28, 0.34);
        }
    }

    if (vType < 0.0) {
        float wave = sin(vFragPos.x * 0.9 + uTime * 2.2) * cos(vFragPos.z * 0.9 - uTime * 1.6);
        vec3 waterBase = isNight ? vec3(0.02, 0.06, 0.13) : baseCol;
        vec3 waterTint = waterBase + vec3(0.012, 0.028, 0.045) * wave;
        vec3 halfDir = normalize(lightDir + viewDir);
        float spec = pow(max(dot(norm, halfDir), 0.0), 56.0);
        vec3 moonSpec = isNight ? vec3(0.32, 0.46, 0.68) : vec3(0.28, 0.34, 0.38);
        baseCol = waterTint + moonSpec * spec;
    }

    vec3 lightTint = isNight ? vec3(0.68, 0.78, 0.98) : vec3(1.0, 0.98, 0.95);
    vec3 lit = baseCol * (ambient + diff * (isNight ? 0.42 : 0.68)) * lightTint;

    // Iluminación arquitectónica 3-puntos + maqueta urbana 3D para edificaciones (vType == 2.0)
    if (vType > 1.5 && vType < 2.5) {
        float wallMask = 1.0 - smoothstep(0.35, 0.75, abs(norm.y));
        float roofMask = smoothstep(0.65, 0.95, norm.y);

        // Iluminación direccional 3-puntos: sol cálido lateral + luz de relleno fría + rim light en aristas
        vec3 fillDir = normalize(vec3(-0.65, 0.45, -0.55));
        float keyDiff = max(dot(norm, lightDir), 0.0);
        float fillDiff = max(dot(norm, fillDir), 0.0);
        float rim = pow(1.0 - max(dot(norm, viewDir), 0.0), 2.5);
        vec3 threePt = baseCol * (0.34 + 0.68 * keyDiff * vec3(1.0, 0.96, 0.88) + 0.30 * fillDiff * vec3(0.72, 0.84, 1.0));
        threePt += vec3(0.45, 0.62, 0.85) * rim * (isNight ? 0.12 : 0.22);

        // Sombra de contacto suave (AO) en la base contra la calle
        float aoBase = mix(0.62, 1.0, smoothstep(0.0, 1.4, max(0.0, vFragPos.y - 0.1)));
        lit = mix(lit, threePt, isNight ? 0.55 : 0.88) * aoBase;

        // Azoteas oscuras con borde perimetral iluminado y cornisa neón en torres altas
        if (roofMask > 0.1) {
            lit *= mix(1.0, 0.78, roofMask);
            float edgeDist = min(abs(fract(vFragPos.x * 0.40) - 0.5), abs(fract(vFragPos.z * 0.40) - 0.5));
            float cornice = smoothstep(0.42, 0.49, edgeDist);
            lit += vec3(0.18, 0.22, 0.28) * cornice * roofMask;
            if (vFragPos.y > 4.0 && cornice > 0.2) {
                float bId = hash21(floor(vFragPos.xz * 0.25));
                vec3 neonCol = (bId > 0.5) ? vec3(0.15, 0.55, 1.0) : vec3(1.0, 0.20, 0.15);
                lit += neonCol * (isNight ? 0.95 : 0.40) * cornice * roofMask;
            }
        }

        // Cuadrícula densa de pisos y ventanas en todas las paredes verticales de la malla GIS
        if (wallMask > 0.1) {
            float floorCoord = vFragPos.y * 5.5;
            float colCoord = (vFragPos.x + vFragPos.z) * 4.5;
            float floorId = floor(floorCoord);
            float colId = floor(colCoord);
            float fy = fract(floorCoord);
            float fx = fract(colCoord);
            float frame = step(0.24, fy) * step(0.20, fx);
            float bldgHash = hash21(floor(vFragPos.xz * 0.25));
            float rnd = hash21(vec2(floorId, colId) + bldgHash * 17.0);

            if (frame > 0.5) {
                float fresnel = pow(1.0 - max(dot(norm, viewDir), 0.0), 3.0);
                vec3 halfDirG = normalize(lightDir + viewDir);
                float specG = pow(max(dot(norm, halfDirG), 0.0), 48.0);
                vec3 glassSky = isNight ? vec3(0.05, 0.08, 0.14) : vec3(0.22, 0.36, 0.52);
                vec3 glassCol = mix(glassSky, vec3(0.65, 0.82, 1.0), fresnel * 0.55);
                glassCol += vec3(0.95, 0.97, 1.0) * specG * (isNight ? 0.25 : 0.65);
                lit = mix(lit, glassCol, wallMask * 0.78);

                vec2 centerDist = abs(vec2(fx, fy) - vec2(0.60, 0.62)) * 2.0;
                float innerGlow = clamp(1.15 - length(centerDist) * 0.60, 0.25, 1.0);
                float flicker = (vLocalWaveAmp > 0.45 && rnd > 0.86) ? (0.35 + 0.65 * step(0.0, sin(uTime * 24.0 + rnd * 40.0))) : 1.0;
                if (rnd > 0.50) {
                    vec3 winCol = (rnd > 0.84)
                        ? vec3(0.35, 0.85, 1.0)
                        : ((rnd > 0.67) ? vec3(0.85, 0.93, 1.0) : vec3(1.0, 0.82, 0.48));
                    float glowStrength = isNight ? 0.95 : 0.24;
                    lit += winCol * (glowStrength * innerGlow * wallMask * flicker);
                }
            } else {
                // Losas oscuras entre pisos y marcos verticales
                lit *= 0.65;
            }
        }
    }

    // 2) Alumbrado público cálido en avenidas principales, Malecón y parques
    if (isNight && vType < 2.2) {
        float onLarco = exp(-pow((vFragPos.x - 2.2) / 1.9, 2.0));
        float onBenavides = exp(-pow((vFragPos.z - 5.0) / 1.9, 2.0));
        float onPardo = exp(-pow((vFragPos.z + 1.5) / 1.8, 2.0)) * step(vFragPos.x, 0.0);
        float onArequipa = exp(-pow((vFragPos.x + 1.2) / 1.8, 2.0)) * step(vFragPos.z, 0.0);
        float onAngamos = exp(-pow((vFragPos.z + 14.5) / 1.8, 2.0));
        float on28Julio = exp(-pow((vFragPos.z - 12.2) / 1.8, 2.0));
        float coastX = -17.0 - 0.18 * vFragPos.z;
        float onMalecon = exp(-pow((vFragPos.x - (coastX + 3.2)) / 2.2, 2.0));
        float inKennedy = exp(-(pow((vFragPos.x + 0.8) / 3.4, 2.0) + pow((vFragPos.z - 1.4) / 3.4, 2.0)));

        float roadMask = clamp(onLarco + onBenavides + onPardo + onArequipa + onAngamos + on28Julio + onMalecon + inKennedy, 0.0, 1.0);
        float lampGrid = 0.55 + 0.45 * cos(vFragPos.x * 1.45) * cos(vFragPos.z * 1.45);
        lit += vec3(1.0, 0.76, 0.36) * (0.28 * roadMask * lampGrid);
    }
    if (vType > 1.5 && vType < 2.5 && vLocalWaveAmp > 0.35) {
        float stressPulse = (vLocalWaveAmp - 0.35) * (0.5 + 0.5 * sin(uTime * 20.0 + vFragPos.x * 0.5));
        lit = mix(lit, lit + vec3(0.24, 0.06, 0.04), clamp(stressPulse * 0.55, 0.0, 0.35));
    }

    // 3 Frentes de onda sísmica desde el epicentro en el mar (representación sutil y translúcida):
    // 1) Amarillo tenue: Ruido sísmico inicial (sin vibración estructural)
    // 2) Naranja suave: Onda P (Primaria - vibración leve)
    // 3) Rojo moderado: Onda S (Secundaria - remesón fuerte)
    if (vType < 2.8) {
        float d = length(vFragPos.xz - uQuakeCenter.xz);

        if (uNoiseRadius > 0.0) {
            float deltaN = abs(d - uNoiseRadius);
            float coreN = exp(-(deltaN * deltaN) / 0.85);
            float haloN = (1.0 - smoothstep(0.0, 3.2, deltaN)) * 0.35;
            lit = mix(lit, vec3(0.95, 0.86, 0.32), clamp(coreN * 0.28 + haloN * 0.14, 0.0, 0.32));
        }
        if (uPWaveRadius > 0.0) {
            float deltaP = abs(d - uPWaveRadius);
            float coreP = exp(-(deltaP * deltaP) / 1.15);
            float haloP = (1.0 - smoothstep(0.0, 3.8, deltaP)) * 0.38;
            lit = mix(lit, vec3(0.96, 0.56, 0.22), clamp(coreP * 0.34 + haloP * 0.16, 0.0, 0.38));
        }
        if (uSWaveRadius > 0.0) {
            float deltaS = abs(d - uSWaveRadius);
            float coreS = exp(-(deltaS * deltaS) / 1.55);
            float haloS = (1.0 - smoothstep(0.0, 4.6, deltaS)) * 0.42;
            lit = mix(lit, vec3(0.90, 0.24, 0.22), clamp(coreS * 0.40 + haloS * 0.18, 0.0, 0.44));
        }
    }

    if (uViewMode != 1) {
        float sirenPulse = 0.50 + 0.50 * sin(uTime * 14.0);
        for (int i = 0; i < 3; i++) {
            float distS = length(vFragPos - uSirenPositions[i]);
            if (distS < 15.0) {
                float att = (1.0 - distS / 15.0);
                lit += uSirenColors[i] * (att * att * (isNight ? 0.95 : 0.60) * sirenPulse);
            }
        }
    }

    float distCam = length(uViewPos - vFragPos);
    float fogFactor = clamp((distCam - 135.0) / 185.0, 0.0, 0.48);
    vec3 fogCol = isNight ? vec3(0.04, 0.07, 0.13) : ((uViewMode == 2) ? vec3(0.10, 0.16, 0.24) : vec3(0.62, 0.70, 0.78));
    lit = mix(lit, fogCol, fogFactor);

    FragColor = vec4(lit, 1.0);
}
"""

VERTEX_SHADER_HUD = """
#version 330 core
layout (location = 0) in vec2 aPos;
layout (location = 1) in vec2 aTexCoord;

out vec2 vTexCoord;

void main() {
    vTexCoord = aTexCoord;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""

FRAGMENT_SHADER_HUD = """
#version 330 core
in vec2 vTexCoord;
uniform sampler2D uHudTex;
out vec4 FragColor;

void main() {
    FragColor = texture(uHudTex, vTexCoord);
}
"""
