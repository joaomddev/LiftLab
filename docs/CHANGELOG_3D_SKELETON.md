# 🎮 Changelog: 3D Skeleton Data API

> **Data:** Fevereiro 2026  
> **Versão:** 2.1.0  
> **Autor:** Backend Team

---

## 📋 Resumo das Alterações

A API foi atualizada para retornar **dados 3D completos do esqueleto** em cada frame processado. Isto permite à equipa de frontend criar visualizações 3D interativas do corpo do utilizador.

### O que mudou?

| Componente           | Alteração                                               |
| -------------------- | ------------------------------------------------------- |
| `POST /analyze/body` | Novo campo `skeleton_frames` na resposta                |
| `POST /analyze/full` | Novo campo `skeleton_frames` na resposta                |
| Modelos              | Novos tipos: `Landmark3D`, `SkeletonBone`, `Skeleton3D` |

---

## 🆕 Novos Campos na Resposta

### Estrutura `skeleton_frames`

Ambos os endpoints agora retornam um array `skeleton_frames` com dados 3D para **cada frame** do vídeo:

```json
{
  "success": true,
  "video_url": "/download/body_abc123.mp4",
  "frames_processed": 150,
  "skeleton_frames": [
    {
      "frame_width": 1920,
      "frame_height": 1080,
      "landmarks": [...],
      "bones": [...]
    },
    // ... um objeto por frame
  ]
}
```

> ⚠️ **NOTA:** O array `skeleton_frames` tem o mesmo tamanho que `frames_processed`. Se um frame não tiver pose detectada, o objeto terá `landmarks: []` vazio.

---

## 📐 Estrutura dos Dados

### Landmark3D

Cada landmark representa um ponto do corpo:

```typescript
interface Landmark3D {
  // Identificação
  name: string; // Ex: "left_shoulder", "right_knee"
  index: number; // 0-32 (índice MediaPipe)

  // Coordenadas normalizadas (0-1)
  x: number; // 0 = esquerda, 1 = direita
  y: number; // 0 = topo, 1 = baixo
  z: number; // Profundidade relativa aos quadris
  // Negativo = mais perto da câmera

  // Confiança da deteção
  visibility: number; // 0-1 (usar threshold de 0.5)

  // Coordenadas em pixels (para overlay 2D)
  pixel_x: number;
  pixel_y: number;

  // Coordenadas mundo (metros) - OPCIONAL
  world_x: number | null; // Posição real em metros
  world_y: number | null; // Origem = centro dos quadris
  world_z: number | null;
}
```

### SkeletonBone

Cada bone define uma ligação entre dois landmarks:

```typescript
interface SkeletonBone {
  start_index: number; // Índice do landmark inicial
  end_index: number; // Índice do landmark final
  start_name: string; // Nome do landmark inicial
  end_name: string; // Nome do landmark final
}
```

### Skeleton3D (por frame)

```typescript
interface Skeleton3D {
  landmarks: Landmark3D[]; // 33 landmarks (ou 0 se não detectado)
  bones: SkeletonBone[]; // 35 conexões
  frame_width: number; // Largura do frame original
  frame_height: number; // Altura do frame original
}
```

---

## 🦴 Lista Completa de Landmarks (33 pontos)

| Index | Nome               | Grupo | Descrição PT                  |
| ----- | ------------------ | ----- | ----------------------------- |
| 0     | `nose`             | Face  | Nariz                         |
| 1     | `left_eye_inner`   | Face  | Olho esquerdo (canto interno) |
| 2     | `left_eye`         | Face  | Olho esquerdo (centro)        |
| 3     | `left_eye_outer`   | Face  | Olho esquerdo (canto externo) |
| 4     | `right_eye_inner`  | Face  | Olho direito (canto interno)  |
| 5     | `right_eye`        | Face  | Olho direito (centro)         |
| 6     | `right_eye_outer`  | Face  | Olho direito (canto externo)  |
| 7     | `left_ear`         | Face  | Orelha esquerda               |
| 8     | `right_ear`        | Face  | Orelha direita                |
| 9     | `mouth_left`       | Face  | Boca (canto esquerdo)         |
| 10    | `mouth_right`      | Face  | Boca (canto direito)          |
| 11    | `left_shoulder`    | Torso | Ombro esquerdo                |
| 12    | `right_shoulder`   | Torso | Ombro direito                 |
| 13    | `left_elbow`       | Braço | Cotovelo esquerdo             |
| 14    | `right_elbow`      | Braço | Cotovelo direito              |
| 15    | `left_wrist`       | Braço | Pulso esquerdo                |
| 16    | `right_wrist`      | Braço | Pulso direito                 |
| 17    | `left_pinky`       | Mão   | Mindinho esquerdo             |
| 18    | `right_pinky`      | Mão   | Mindinho direito              |
| 19    | `left_index`       | Mão   | Indicador esquerdo            |
| 20    | `right_index`      | Mão   | Indicador direito             |
| 21    | `left_thumb`       | Mão   | Polegar esquerdo              |
| 22    | `right_thumb`      | Mão   | Polegar direito               |
| 23    | `left_hip`         | Torso | Anca esquerda                 |
| 24    | `right_hip`        | Torso | Anca direita                  |
| 25    | `left_knee`        | Perna | Joelho esquerdo               |
| 26    | `right_knee`       | Perna | Joelho direito                |
| 27    | `left_ankle`       | Perna | Tornozelo esquerdo            |
| 28    | `right_ankle`      | Perna | Tornozelo direito             |
| 29    | `left_heel`        | Pé    | Calcanhar esquerdo            |
| 30    | `right_heel`       | Pé    | Calcanhar direito             |
| 31    | `left_foot_index`  | Pé    | Ponta do pé esquerdo          |
| 32    | `right_foot_index` | Pé    | Ponta do pé direito           |

---

## 🔗 Lista de Bones (35 conexões)

O array `bones` já vem com todas as conexões necessárias. Grupos:

### Face (9 conexões)

```
nose → left_eye_inner → left_eye → left_eye_outer → left_ear
nose → right_eye_inner → right_eye → right_eye_outer → right_ear
mouth_left → mouth_right
```

### Torso (4 conexões)

```
left_shoulder ←→ right_shoulder
left_shoulder → left_hip
right_shoulder → right_hip
left_hip ←→ right_hip
```

### Braço Esquerdo (6 conexões)

```
left_shoulder → left_elbow → left_wrist → left_pinky
                                       → left_index
                                       → left_thumb
left_pinky ←→ left_index
```

### Braço Direito (6 conexões)

```
right_shoulder → right_elbow → right_wrist → right_pinky
                                          → right_index
                                          → right_thumb
right_pinky ←→ right_index
```

### Perna Esquerda (5 conexões)

```
left_hip → left_knee → left_ankle → left_heel
                                  → left_foot_index
left_heel ←→ left_foot_index
```

### Perna Direita (5 conexões)

```
right_hip → right_knee → right_ankle → right_heel
                                     → right_foot_index
right_heel ←→ right_foot_index
```

---

## 📊 Sistemas de Coordenadas

### 1. Coordenadas Normalizadas (x, y, z)

```
┌────────────────────────────┐
│ (0,0)              (1,0)   │
│                            │
│         FRAME              │
│                            │
│ (0,1)              (1,1)   │
└────────────────────────────┘

z: negativo = mais perto da câmera
   positivo = mais longe
```

**Usar para:** Posicionamento relativo, overlay 2D

### 2. Coordenadas World (world_x, world_y, world_z)

```
         +Y (cima)
          │
          │
          │
          └───────── +X (direita da pessoa)
         /
        /
       +Z (frente, para a câmera)

Origem: Centro dos quadris
Unidade: Metros
```

**Usar para:** Renderização 3D com escala real, cálculos de distância

> ⚠️ **IMPORTANTE:** `world_*` pode ser `null` se o MediaPipe não conseguir estimar a escala real.

---

## 💻 Implementação Frontend

### Conversão para Three.js

```typescript
function landmarkToThreeJS(landmark: Landmark3D): THREE.Vector3 {
  // Opção 1: Usar world coordinates (preferível)
  if (landmark.world_x !== null) {
    return new THREE.Vector3(
      landmark.world_x,
      -landmark.world_y!, // Inverter Y (Three.js Y aponta para cima)
      -landmark.world_z!, // Inverter Z (câmera olha para -Z em Three.js)
    );
  }

  // Opção 2: Usar coordenadas normalizadas
  return new THREE.Vector3(
    (landmark.x - 0.5) * 2, // Centrar: -1 a 1
    -(landmark.y - 0.5) * 2, // Inverter e centrar
    -landmark.z * 2, // Escalar profundidade
  );
}
```

### Filtrar Landmarks Invisíveis

```typescript
const VISIBILITY_THRESHOLD = 0.5;

function isVisible(landmark: Landmark3D): boolean {
  return landmark.visibility >= VISIBILITY_THRESHOLD;
}

// Só desenhar bones onde ambos os pontos são visíveis
function shouldDrawBone(bone: SkeletonBone, landmarks: Landmark3D[]): boolean {
  const start = landmarks.find((l) => l.index === bone.start_index);
  const end = landmarks.find((l) => l.index === bone.end_index);

  return start && end && isVisible(start) && isVisible(end);
}
```

### Animação Frame a Frame

```typescript
class SkeletonPlayer {
  private frames: Skeleton3D[];
  private currentFrame: number = 0;
  private fps: number;

  constructor(skeletonFrames: Skeleton3D[], videoFps: number) {
    this.frames = skeletonFrames;
    this.fps = videoFps;
  }

  // Chamar a cada frame de animação
  update(deltaTime: number): Skeleton3D | null {
    const frameInterval = 1000 / this.fps;

    // Avançar frame baseado no tempo
    this.currentFrame++;
    if (this.currentFrame >= this.frames.length) {
      this.currentFrame = 0; // Loop
    }

    return this.frames[this.currentFrame];
  }

  seekTo(frameIndex: number): void {
    this.currentFrame = Math.max(
      0,
      Math.min(frameIndex, this.frames.length - 1),
    );
  }
}
```

---

## 🎨 Estilo Visual Recomendado

Para manter consistência com o vídeo processado:

```typescript
// Cores (em hex para Three.js)
const COLORS = {
  SKELETON_LINE: 0x39ff14, // Verde néon
  JOINT_BORDER: 0xffff00, // Amarelo
  JOINT_CENTER: 0x000000, // Preto
  HEAD_JOINTS: 0xffff00, // Amarelo (face)
  ATHLIFYR_GOLD: 0xf5c356, // Dourado marca
};

// Tamanhos (em unidades world)
const SIZES = {
  MAJOR_JOINT: 0.025, // Ombros, ancas, joelhos
  MINOR_JOINT: 0.015, // Cotovelos, pulsos, tornozelos
  HEAD_JOINT: 0.01, // Pontos da face
  BONE_WIDTH: 0.008, // Espessura dos ossos
};

// Quais são "major joints"
const MAJOR_JOINTS = [11, 12, 23, 24, 25, 26]; // shoulders, hips, knees
```

---

## ⚡ Performance Tips

### 1. Não recriar geometrias

```typescript
// ❌ MAU - Criar nova esfera em cada frame
function updateJoint(position: Vector3) {
  const sphere = new THREE.SphereGeometry(0.02);
  // ...
}

// ✅ BOM - Reutilizar geometria
const jointGeometry = new THREE.SphereGeometry(0.02, 8, 8);
const joints = landmarks.map(() => new THREE.Mesh(jointGeometry, material));
```

### 2. Usar BufferGeometry para bones

```typescript
// Atualizar posições em vez de recriar linhas
const positions = lineGeometry.attributes.position.array;
positions[0] = start.x;
positions[1] = start.y;
positions[2] = start.z;
positions[3] = end.x;
positions[4] = end.y;
positions[5] = end.z;
lineGeometry.attributes.position.needsUpdate = true;
```

### 3. Skip frames vazios

```typescript
if (frame.landmarks.length === 0) {
  // Não há pose neste frame, esconder skeleton
  skeletonGroup.visible = false;
  return;
}
skeletonGroup.visible = true;
```

### 4. Level of Detail (LOD)

```typescript
// Reduzir segmentos de esfera para câmera distante
const segments = cameraDistance > 5 ? 6 : 16;
const geometry = new THREE.SphereGeometry(radius, segments, segments);
```

---

## 📱 Considerações Mobile

### Memória

- Cada frame pode ter ~33 landmarks × ~12 campos = ~400 campos
- Para vídeo de 30fps × 60s = 1800 frames
- Total: ~720,000 valores por vídeo
- **Sugestão:** Streaming ou paginação para vídeos longos

### Rendering

- Usar `requestAnimationFrame` em vez de `setInterval`
- Considerar WebGL 2.0 para melhor performance
- Em iOS, preferir SceneKit sobre Three.js em WebView

---

## 🔄 Backward Compatibility

- Os campos existentes (`video_url`, `average_angles`, etc.) não mudaram
- `skeleton_frames` é **adicional** - apps antigas podem ignorá-lo
- O vídeo processado continua a incluir o overlay visual

---

## 📚 Recursos Adicionais

- **Guia de Implementação 3D:** `docs/3D_SKELETON_GUIDE.md`
- **API Documentation:** `docs/API_DOCUMENTATION.md`
- **MediaPipe Pose:** https://google.github.io/mediapipe/solutions/pose.html

---

## ❓ FAQ

### O array `skeleton_frames` está vazio?

Verifica se o vídeo tem pessoas visíveis. A API só detecta poses de humanos.

### `world_x/y/z` são sempre null?

Normal em alguns casos - o MediaPipe precisa de certas condições para estimar escala real. Usa as coordenadas normalizadas como fallback.

### Como sincronizar com o vídeo?

O array `skeleton_frames[i]` corresponde ao frame `i` do vídeo. Usa o `fps` retornado para timing.

### Posso pedir menos frames?

Usa o parâmetro `max_duration_sec` para limitar a duração do vídeo processado.

---

**Questões? Contactar equipa de Backend** 🚀
