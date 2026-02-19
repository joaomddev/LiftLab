# 🦴 Guia de Renderização 3D do Esqueleto

Este guia mostra como usar os dados 3D retornados pela API para renderizar o esqueleto em 3D no frontend usando **Three.js**.

## 📊 Estrutura dos Dados 3D

A API `/analyze/body` retorna um array `skeleton_frames` com dados 3D para cada frame:

```json
{
  "success": true,
  "video_url": "/download/body_abc123.mp4",
  "frames_processed": 150,
  "skeleton_frames": [
    {
      "frame_width": 1920,
      "frame_height": 1080,
      "landmarks": [
        {
          "name": "nose",
          "index": 0,
          "x": 0.5234,
          "y": 0.1823,
          "z": -0.0145,
          "visibility": 0.998,
          "pixel_x": 1005,
          "pixel_y": 197,
          "world_x": 0.0234,
          "world_y": -0.4521,
          "world_z": 0.8923
        }
        // ... 32 more landmarks
      ],
      "bones": [
        {
          "start_index": 11,
          "end_index": 12,
          "start_name": "left_shoulder",
          "end_name": "right_shoulder"
        }
        // ... more bone connections
      ]
    }
    // ... more frames
  ]
}
```

## 📐 Sistema de Coordenadas

### Coordenadas Normalizadas (x, y, z)

- **x**: 0-1, esquerda para direita
- **y**: 0-1, topo para baixo
- **z**: Profundidade relativa (negativo = mais perto da câmera)

### Coordenadas World (world_x, world_y, world_z)

- Coordenadas em **metros** no espaço real
- Origem centrada nos quadris
- Disponível quando MediaPipe consegue estimar escala real

## 🎮 Three.js - Implementação Completa

### 1. Setup Básico

```typescript
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls";

interface Landmark3D {
  name: string;
  index: number;
  x: number;
  y: number;
  z: number;
  visibility: number;
  pixel_x: number;
  pixel_y: number;
  world_x?: number;
  world_y?: number;
  world_z?: number;
}

interface SkeletonBone {
  start_index: number;
  end_index: number;
  start_name: string;
  end_name: string;
}

interface SkeletonFrame {
  landmarks: Landmark3D[];
  bones: SkeletonBone[];
  frame_width: number;
  frame_height: number;
}

class Skeleton3DRenderer {
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private renderer: THREE.WebGLRenderer;
  private controls: OrbitControls;

  private jointMeshes: Map<number, THREE.Mesh> = new Map();
  private boneMeshes: THREE.Line[] = [];

  // Colors
  private readonly JOINT_COLOR = 0x00ff00; // Neon green
  private readonly BONE_COLOR = 0x39ff14; // Bright green
  private readonly HEAD_COLOR = 0xffff00; // Yellow for head

  constructor(container: HTMLElement) {
    // Scene setup
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x1a1a2e);

    // Camera
    this.camera = new THREE.PerspectiveCamera(
      60,
      container.clientWidth / container.clientHeight,
      0.1,
      1000,
    );
    this.camera.position.set(0, 0, 3);

    // Renderer
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setSize(container.clientWidth, container.clientHeight);
    this.renderer.setPixelRatio(window.devicePixelRatio);
    container.appendChild(this.renderer.domElement);

    // Controls
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.05;

    // Lighting
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.5);
    this.scene.add(ambientLight);

    const directionalLight = new THREE.DirectionalLight(0xffffff, 0.8);
    directionalLight.position.set(5, 10, 7.5);
    this.scene.add(directionalLight);

    // Grid helper (floor)
    const gridHelper = new THREE.GridHelper(2, 20, 0x444444, 0x222222);
    gridHelper.position.y = -1;
    this.scene.add(gridHelper);

    // Create initial joint meshes
    this.createJoints();

    // Animation loop
    this.animate();

    // Handle resize
    window.addEventListener("resize", () => this.onResize(container));
  }

  private createJoints(): void {
    const jointGeometry = new THREE.SphereGeometry(0.02, 16, 16);
    const jointMaterial = new THREE.MeshStandardMaterial({
      color: this.JOINT_COLOR,
      emissive: this.JOINT_COLOR,
      emissiveIntensity: 0.3,
    });

    // Create 33 joints (MediaPipe has 33 landmarks)
    for (let i = 0; i < 33; i++) {
      const mesh = new THREE.Mesh(jointGeometry, jointMaterial.clone());
      mesh.visible = false;
      this.scene.add(mesh);
      this.jointMeshes.set(i, mesh);
    }
  }

  updateSkeleton(frame: SkeletonFrame): void {
    if (!frame.landmarks || frame.landmarks.length === 0) {
      // Hide all joints if no pose detected
      this.jointMeshes.forEach((mesh) => (mesh.visible = false));
      this.boneMeshes.forEach((bone) => (bone.visible = false));
      return;
    }

    // Update joint positions
    for (const landmark of frame.landmarks) {
      const mesh = this.jointMeshes.get(landmark.index);
      if (!mesh) continue;

      // Use world coordinates if available, otherwise normalized
      let x, y, z;
      if (landmark.world_x !== null && landmark.world_x !== undefined) {
        x = landmark.world_x;
        y = -landmark.world_y!; // Invert Y for Three.js
        z = -landmark.world_z!; // Invert Z (camera facing)
      } else {
        // Convert normalized coords to scene space
        x = (landmark.x - 0.5) * 2;
        y = -(landmark.y - 0.5) * 2; // Invert Y
        z = -landmark.z * 2;
      }

      mesh.position.set(x, y, z);
      mesh.visible = landmark.visibility > 0.5;

      // Color coding for different body parts
      const material = mesh.material as THREE.MeshStandardMaterial;
      if (landmark.index <= 10) {
        // Head landmarks - yellow
        material.color.setHex(this.HEAD_COLOR);
        material.emissive.setHex(this.HEAD_COLOR);
      } else {
        // Body landmarks - green
        material.color.setHex(this.JOINT_COLOR);
        material.emissive.setHex(this.JOINT_COLOR);
      }
    }

    // Clear old bones
    this.boneMeshes.forEach((bone) => {
      this.scene.remove(bone);
      bone.geometry.dispose();
    });
    this.boneMeshes = [];

    // Create new bones
    const boneMaterial = new THREE.LineBasicMaterial({
      color: this.BONE_COLOR,
      linewidth: 2,
    });

    for (const bone of frame.bones) {
      const startLandmark = frame.landmarks.find(
        (l) => l.index === bone.start_index,
      );
      const endLandmark = frame.landmarks.find(
        (l) => l.index === bone.end_index,
      );

      if (!startLandmark || !endLandmark) continue;
      if (startLandmark.visibility < 0.5 || endLandmark.visibility < 0.5)
        continue;

      const points = [];

      // Use world coordinates if available
      if (
        startLandmark.world_x !== null &&
        startLandmark.world_x !== undefined
      ) {
        points.push(
          new THREE.Vector3(
            startLandmark.world_x,
            -startLandmark.world_y!,
            -startLandmark.world_z!,
          ),
        );
        points.push(
          new THREE.Vector3(
            endLandmark.world_x!,
            -endLandmark.world_y!,
            -endLandmark.world_z!,
          ),
        );
      } else {
        points.push(
          new THREE.Vector3(
            (startLandmark.x - 0.5) * 2,
            -(startLandmark.y - 0.5) * 2,
            -startLandmark.z * 2,
          ),
        );
        points.push(
          new THREE.Vector3(
            (endLandmark.x - 0.5) * 2,
            -(endLandmark.y - 0.5) * 2,
            -endLandmark.z * 2,
          ),
        );
      }

      const geometry = new THREE.BufferGeometry().setFromPoints(points);
      const line = new THREE.Line(geometry, boneMaterial);
      this.scene.add(line);
      this.boneMeshes.push(line);
    }
  }

  private animate(): void {
    requestAnimationFrame(() => this.animate());
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  private onResize(container: HTMLElement): void {
    this.camera.aspect = container.clientWidth / container.clientHeight;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(container.clientWidth, container.clientHeight);
  }

  dispose(): void {
    this.renderer.dispose();
    this.jointMeshes.forEach((mesh) => {
      mesh.geometry.dispose();
      (mesh.material as THREE.Material).dispose();
    });
    this.boneMeshes.forEach((bone) => {
      bone.geometry.dispose();
      (bone.material as THREE.Material).dispose();
    });
  }
}
```

### 2. Player de Animação

```typescript
class SkeletonAnimationPlayer {
  private renderer: Skeleton3DRenderer;
  private frames: SkeletonFrame[];
  private currentFrame: number = 0;
  private fps: number;
  private isPlaying: boolean = false;
  private animationId: number | null = null;
  private lastFrameTime: number = 0;

  constructor(
    container: HTMLElement,
    frames: SkeletonFrame[],
    fps: number = 30,
  ) {
    this.renderer = new Skeleton3DRenderer(container);
    this.frames = frames;
    this.fps = fps;

    // Show first frame
    if (frames.length > 0) {
      this.renderer.updateSkeleton(frames[0]);
    }
  }

  play(): void {
    if (this.isPlaying) return;
    this.isPlaying = true;
    this.lastFrameTime = performance.now();
    this.animate();
  }

  pause(): void {
    this.isPlaying = false;
    if (this.animationId !== null) {
      cancelAnimationFrame(this.animationId);
      this.animationId = null;
    }
  }

  stop(): void {
    this.pause();
    this.currentFrame = 0;
    if (this.frames.length > 0) {
      this.renderer.updateSkeleton(this.frames[0]);
    }
  }

  seekToFrame(frameIndex: number): void {
    this.currentFrame = Math.max(
      0,
      Math.min(frameIndex, this.frames.length - 1),
    );
    if (this.frames.length > 0) {
      this.renderer.updateSkeleton(this.frames[this.currentFrame]);
    }
  }

  setSpeed(multiplier: number): void {
    this.fps = 30 * multiplier; // Base fps * speed multiplier
  }

  private animate(): void {
    if (!this.isPlaying) return;

    const now = performance.now();
    const elapsed = now - this.lastFrameTime;
    const frameInterval = 1000 / this.fps;

    if (elapsed >= frameInterval) {
      this.currentFrame++;

      if (this.currentFrame >= this.frames.length) {
        this.currentFrame = 0; // Loop
      }

      this.renderer.updateSkeleton(this.frames[this.currentFrame]);
      this.lastFrameTime = now - (elapsed % frameInterval);
    }

    this.animationId = requestAnimationFrame(() => this.animate());
  }

  get totalFrames(): number {
    return this.frames.length;
  }

  get currentFrameIndex(): number {
    return this.currentFrame;
  }

  dispose(): void {
    this.stop();
    this.renderer.dispose();
  }
}
```

### 3. Uso no React

```tsx
import React, { useEffect, useRef, useState } from "react";

interface SkeletonViewerProps {
  videoFile: File;
  apiUrl: string;
}

export const SkeletonViewer: React.FC<SkeletonViewerProps> = ({
  videoFile,
  apiUrl,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const playerRef = useRef<SkeletonAnimationPlayer | null>(null);
  const [loading, setLoading] = useState(true);
  const [currentFrame, setCurrentFrame] = useState(0);
  const [totalFrames, setTotalFrames] = useState(0);

  useEffect(() => {
    const analyzeVideo = async () => {
      setLoading(true);

      const formData = new FormData();
      formData.append("video", videoFile);
      formData.append("show_angles", "true");

      const response = await fetch(`${apiUrl}/analyze/body`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (data.success && containerRef.current && data.skeleton_frames) {
        playerRef.current = new SkeletonAnimationPlayer(
          containerRef.current,
          data.skeleton_frames,
          30, // fps
        );
        setTotalFrames(data.skeleton_frames.length);
      }

      setLoading(false);
    };

    analyzeVideo();

    return () => {
      playerRef.current?.dispose();
    };
  }, [videoFile, apiUrl]);

  return (
    <div className="skeleton-viewer">
      {loading && <div className="loading">A processar vídeo...</div>}

      <div ref={containerRef} style={{ width: "100%", height: "500px" }} />

      <div className="controls">
        <button onClick={() => playerRef.current?.play()}>▶️ Play</button>
        <button onClick={() => playerRef.current?.pause()}>⏸️ Pause</button>
        <button onClick={() => playerRef.current?.stop()}>⏹️ Stop</button>

        <input
          type="range"
          min={0}
          max={totalFrames - 1}
          value={currentFrame}
          onChange={(e) => {
            const frame = parseInt(e.target.value);
            setCurrentFrame(frame);
            playerRef.current?.seekToFrame(frame);
          }}
        />

        <span>
          {currentFrame} / {totalFrames}
        </span>
      </div>
    </div>
  );
};
```

## 📱 Uso em Swift (SceneKit)

```swift
import SceneKit

class SkeletonRenderer {
    let scene: SCNScene
    var jointNodes: [Int: SCNNode] = [:]
    var boneNodes: [SCNNode] = []

    // Cores
    let jointColor = UIColor(red: 0, green: 1, blue: 0, alpha: 1) // Verde
    let boneColor = UIColor(red: 0.22, green: 1, blue: 0.08, alpha: 1) // Verde néon

    init() {
        self.scene = SCNScene()
        scene.background.contents = UIColor(red: 0.1, green: 0.1, blue: 0.18, alpha: 1)
        createJoints()
    }

    private func createJoints() {
        for i in 0..<33 {
            let sphere = SCNSphere(radius: 0.02)
            sphere.firstMaterial?.diffuse.contents = jointColor
            sphere.firstMaterial?.emission.contents = jointColor

            let node = SCNNode(geometry: sphere)
            node.isHidden = true
            scene.rootNode.addChildNode(node)
            jointNodes[i] = node
        }
    }

    func updateSkeleton(frame: SkeletonFrame) {
        // Atualizar posições das articulações
        for landmark in frame.landmarks {
            guard let node = jointNodes[landmark.index] else { continue }

            let x: Float
            let y: Float
            let z: Float

            if let wx = landmark.worldX, let wy = landmark.worldY, let wz = landmark.worldZ {
                x = Float(wx)
                y = Float(-wy)
                z = Float(-wz)
            } else {
                x = Float((landmark.x - 0.5) * 2)
                y = Float(-(landmark.y - 0.5) * 2)
                z = Float(-landmark.z * 2)
            }

            node.position = SCNVector3(x, y, z)
            node.isHidden = landmark.visibility < 0.5
        }

        // Remover ossos antigos
        for bone in boneNodes {
            bone.removeFromParentNode()
        }
        boneNodes.removeAll()

        // Criar novos ossos
        for bone in frame.bones {
            guard let startLm = frame.landmarks.first(where: { $0.index == bone.startIndex }),
                  let endLm = frame.landmarks.first(where: { $0.index == bone.endIndex }),
                  startLm.visibility >= 0.5, endLm.visibility >= 0.5 else { continue }

            let lineNode = createLine(
                from: jointNodes[bone.startIndex]!.position,
                to: jointNodes[bone.endIndex]!.position
            )
            scene.rootNode.addChildNode(lineNode)
            boneNodes.append(lineNode)
        }
    }

    private func createLine(from: SCNVector3, to: SCNVector3) -> SCNNode {
        let vector = SCNVector3(to.x - from.x, to.y - from.y, to.z - from.z)
        let distance = sqrt(vector.x*vector.x + vector.y*vector.y + vector.z*vector.z)

        let cylinder = SCNCylinder(radius: 0.005, height: CGFloat(distance))
        cylinder.firstMaterial?.diffuse.contents = boneColor

        let node = SCNNode(geometry: cylinder)
        node.position = SCNVector3(
            (from.x + to.x) / 2,
            (from.y + to.y) / 2,
            (from.z + to.z) / 2
        )

        // Rotação para alinhar com os pontos
        node.look(at: to, up: SCNVector3(0, 1, 0), localFront: SCNVector3(0, 1, 0))

        return node
    }
}
```

## 🤖 Uso em Kotlin (Android - OpenGL ES)

```kotlin
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

data class Landmark3D(
    val name: String,
    val index: Int,
    val x: Float,
    val y: Float,
    val z: Float,
    val visibility: Float,
    val worldX: Float?,
    val worldY: Float?,
    val worldZ: Float?
)

data class SkeletonBone(
    val startIndex: Int,
    val endIndex: Int
)

data class SkeletonFrame(
    val landmarks: List<Landmark3D>,
    val bones: List<SkeletonBone>
)

class SkeletonRenderer : GLSurfaceView.Renderer {

    private var currentFrame: SkeletonFrame? = null

    // Shaders
    private val vertexShaderCode = """
        attribute vec4 vPosition;
        uniform mat4 uMVPMatrix;
        void main() {
            gl_Position = uMVPMatrix * vPosition;
            gl_PointSize = 10.0;
        }
    """.trimIndent()

    private val fragmentShaderCode = """
        precision mediump float;
        uniform vec4 vColor;
        void main() {
            gl_FragColor = vColor;
        }
    """.trimIndent()

    private var program: Int = 0

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0.1f, 0.1f, 0.18f, 1.0f)

        // Compile shaders
        val vertexShader = loadShader(GLES20.GL_VERTEX_SHADER, vertexShaderCode)
        val fragmentShader = loadShader(GLES20.GL_FRAGMENT_SHADER, fragmentShaderCode)

        program = GLES20.glCreateProgram()
        GLES20.glAttachShader(program, vertexShader)
        GLES20.glAttachShader(program, fragmentShader)
        GLES20.glLinkProgram(program)
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES20.glViewport(0, 0, width, height)
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)

        val frame = currentFrame ?: return

        GLES20.glUseProgram(program)

        // Draw joints
        for (landmark in frame.landmarks) {
            if (landmark.visibility < 0.5f) continue

            val x = landmark.worldX ?: ((landmark.x - 0.5f) * 2f)
            val y = -(landmark.worldY ?: ((landmark.y - 0.5f) * 2f))
            val z = -(landmark.worldZ ?: (landmark.z * 2f))

            drawPoint(x, y, z, floatArrayOf(0f, 1f, 0f, 1f)) // Verde
        }

        // Draw bones
        for (bone in frame.bones) {
            val start = frame.landmarks.find { it.index == bone.startIndex } ?: continue
            val end = frame.landmarks.find { it.index == bone.endIndex } ?: continue

            if (start.visibility < 0.5f || end.visibility < 0.5f) continue

            drawLine(
                start.worldX ?: ((start.x - 0.5f) * 2f),
                -(start.worldY ?: ((start.y - 0.5f) * 2f)),
                -(start.worldZ ?: (start.z * 2f)),
                end.worldX ?: ((end.x - 0.5f) * 2f),
                -(end.worldY ?: ((end.y - 0.5f) * 2f)),
                -(end.worldZ ?: (end.z * 2f)),
                floatArrayOf(0.22f, 1f, 0.08f, 1f) // Verde néon
            )
        }
    }

    fun updateFrame(frame: SkeletonFrame) {
        this.currentFrame = frame
    }

    private fun loadShader(type: Int, shaderCode: String): Int {
        val shader = GLES20.glCreateShader(type)
        GLES20.glShaderSource(shader, shaderCode)
        GLES20.glCompileShader(shader)
        return shader
    }

    private fun drawPoint(x: Float, y: Float, z: Float, color: FloatArray) {
        // Implementation for drawing a point
    }

    private fun drawLine(x1: Float, y1: Float, z1: Float, x2: Float, y2: Float, z2: Float, color: FloatArray) {
        // Implementation for drawing a line
    }
}
```

## 📋 Lista de Landmarks (33 pontos)

| Index | Nome             | Descrição               |
| ----- | ---------------- | ----------------------- |
| 0     | nose             | Nariz                   |
| 1     | left_eye_inner   | Olho esquerdo (interno) |
| 2     | left_eye         | Olho esquerdo (centro)  |
| 3     | left_eye_outer   | Olho esquerdo (externo) |
| 4     | right_eye_inner  | Olho direito (interno)  |
| 5     | right_eye        | Olho direito (centro)   |
| 6     | right_eye_outer  | Olho direito (externo)  |
| 7     | left_ear         | Orelha esquerda         |
| 8     | right_ear        | Orelha direita          |
| 9     | mouth_left       | Boca (esquerda)         |
| 10    | mouth_right      | Boca (direita)          |
| 11    | left_shoulder    | Ombro esquerdo          |
| 12    | right_shoulder   | Ombro direito           |
| 13    | left_elbow       | Cotovelo esquerdo       |
| 14    | right_elbow      | Cotovelo direito        |
| 15    | left_wrist       | Pulso esquerdo          |
| 16    | right_wrist      | Pulso direito           |
| 17    | left_pinky       | Mindinho esquerdo       |
| 18    | right_pinky      | Mindinho direito        |
| 19    | left_index       | Indicador esquerdo      |
| 20    | right_index      | Indicador direito       |
| 21    | left_thumb       | Polegar esquerdo        |
| 22    | right_thumb      | Polegar direito         |
| 23    | left_hip         | Anca esquerda           |
| 24    | right_hip        | Anca direita            |
| 25    | left_knee        | Joelho esquerdo         |
| 26    | right_knee       | Joelho direito          |
| 27    | left_ankle       | Tornozelo esquerdo      |
| 28    | right_ankle      | Tornozelo direito       |
| 29    | left_heel        | Calcanhar esquerdo      |
| 30    | right_heel       | Calcanhar direito       |
| 31    | left_foot_index  | Pé esquerdo (ponta)     |
| 32    | right_foot_index | Pé direito (ponta)      |

## 🔗 Conexões de Ossos

O array `bones` contém todas as conexões entre landmarks para desenhar o esqueleto:

- **Face**: Nariz → Olhos, Olhos → Orelhas, Boca
- **Torso**: Ombros, Ombros → Ancas, Ancas
- **Braços**: Ombro → Cotovelo → Pulso → Dedos
- **Pernas**: Anca → Joelho → Tornozelo → Pé

## 💡 Dicas de Performance

1. **Não renderizar frames sem pose**: Se `landmarks` está vazio, salta o frame
2. **Usar visibility threshold**: Só desenha landmarks com `visibility > 0.5`
3. **Reutilizar geometrias**: Não criar novas esferas/linhas em cada frame
4. **Batch rendering**: Agrupar desenhos similares para menos draw calls
5. **Level of Detail**: Para distâncias grandes, usar menos segmentos nas esferas

## 🎨 Personalização Visual

```typescript
// Cores sugeridas (tema Athlifyr)
const ATHLIFYR_GOLD = 0xf5c356; // Dourado marca
const NEON_GREEN = 0x39ff14; // Verde néon
const JOINT_YELLOW = 0xffff00; // Amarelo articulações

// Tamanhos sugeridos
const MAJOR_JOINT_RADIUS = 0.025; // Ombros, ancas, joelhos
const MINOR_JOINT_RADIUS = 0.015; // Cotovelos, pulsos, tornozelos
const HEAD_JOINT_RADIUS = 0.012; // Pontos da face
const BONE_THICKNESS = 0.008; // Espessura dos ossos
```

---

**Desenvolvido para Athlifyr** 🏋️
