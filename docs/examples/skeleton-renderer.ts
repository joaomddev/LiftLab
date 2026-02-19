/**
 * Athlifyr 3D Skeleton Renderer
 * 
 * Exemplo completo de implementação Three.js para renderizar
 * o esqueleto 3D retornado pela API /analyze/body
 * 
 * @author Backend Team
 * @version 2.1.0
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls';

// =============================================================================
// TIPOS - Copiar para o vosso projeto TypeScript
// =============================================================================

export interface Landmark3D {
  name: string;
  index: number;
  x: number;
  y: number;
  z: number;
  visibility: number;
  pixel_x: number;
  pixel_y: number;
  world_x: number | null;
  world_y: number | null;
  world_z: number | null;
}

export interface SkeletonBone {
  start_index: number;
  end_index: number;
  start_name: string;
  end_name: string;
}

export interface Skeleton3D {
  landmarks: Landmark3D[];
  bones: SkeletonBone[];
  frame_width: number;
  frame_height: number;
}

export interface BodyAnalysisResponse {
  success: boolean;
  message: string;
  video_url: string;
  frames_processed: number;
  frames_with_pose: number;
  pose_detection_rate: number;
  duration_sec: number;
  skeleton_frames: Skeleton3D[];
}

// =============================================================================
// CONSTANTES VISUAIS - Cores Athlifyr
// =============================================================================

const COLORS = {
  SKELETON_LINE: 0x39ff14,      // Verde néon (igual ao vídeo)
  JOINT_BORDER: 0xffff00,       // Amarelo
  JOINT_CENTER: 0x000000,       // Preto
  HEAD_COLOR: 0xffff00,         // Amarelo para face
  ATHLIFYR_GOLD: 0xf5c356,      // Dourado da marca
  BACKGROUND: 0x1a1a2e,         // Fundo escuro
  GRID: 0x333333,               // Grid do chão
};

const SIZES = {
  MAJOR_JOINT: 0.025,           // Ombros, ancas, joelhos
  MINOR_JOINT: 0.015,           // Cotovelos, pulsos
  HEAD_JOINT: 0.010,            // Face
  BONE_WIDTH: 3,                // Espessura das linhas
};

// Índices dos joints "grandes"
const MAJOR_JOINT_INDICES = [11, 12, 23, 24, 25, 26];  // shoulders, hips, knees
const HEAD_JOINT_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

const VISIBILITY_THRESHOLD = 0.5;

// =============================================================================
// CLASSE PRINCIPAL
// =============================================================================

export class AthlifyrSkeletonRenderer {
  private scene: THREE.Scene;
  private camera: THREE.PerspectiveCamera;
  private renderer: THREE.WebGLRenderer;
  private controls: OrbitControls;
  
  private jointMeshes: Map<number, THREE.Mesh> = new Map();
  private boneLines: THREE.LineSegments | null = null;
  private skeletonGroup: THREE.Group;
  
  constructor(container: HTMLElement) {
    // Cena
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(COLORS.BACKGROUND);
    
    // Câmera
    const aspect = container.clientWidth / container.clientHeight;
    this.camera = new THREE.PerspectiveCamera(60, aspect, 0.1, 100);
    this.camera.position.set(0, 0, 2.5);
    
    // Renderer
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setSize(container.clientWidth, container.clientHeight);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);
    
    // Controlos de órbita
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.05;
    this.controls.minDistance = 1;
    this.controls.maxDistance = 10;
    
    // Luzes
    this.setupLights();
    
    // Grid (chão)
    this.setupGrid();
    
    // Grupo do esqueleto
    this.skeletonGroup = new THREE.Group();
    this.scene.add(this.skeletonGroup);
    
    // Criar joints
    this.createJoints();
    
    // Resize handler
    window.addEventListener('resize', () => this.onResize(container));
    
    // Iniciar animação
    this.animate();
  }
  
  private setupLights(): void {
    // Luz ambiente
    const ambient = new THREE.AmbientLight(0xffffff, 0.6);
    this.scene.add(ambient);
    
    // Luz direcional
    const directional = new THREE.DirectionalLight(0xffffff, 0.8);
    directional.position.set(5, 10, 7.5);
    this.scene.add(directional);
    
    // Luz de preenchimento
    const fill = new THREE.DirectionalLight(0xffffff, 0.3);
    fill.position.set(-5, 0, -5);
    this.scene.add(fill);
  }
  
  private setupGrid(): void {
    const grid = new THREE.GridHelper(3, 30, COLORS.GRID, COLORS.GRID);
    grid.position.y = -1;
    this.scene.add(grid);
  }
  
  private createJoints(): void {
    // Criar 33 esferas (uma para cada landmark)
    for (let i = 0; i < 33; i++) {
      const radius = this.getJointRadius(i);
      const geometry = new THREE.SphereGeometry(radius, 12, 12);
      const material = new THREE.MeshStandardMaterial({
        color: this.getJointColor(i),
        emissive: this.getJointColor(i),
        emissiveIntensity: 0.3,
        metalness: 0.5,
        roughness: 0.5,
      });
      
      const mesh = new THREE.Mesh(geometry, material);
      mesh.visible = false;
      
      this.skeletonGroup.add(mesh);
      this.jointMeshes.set(i, mesh);
    }
  }
  
  private getJointRadius(index: number): number {
    if (HEAD_JOINT_INDICES.includes(index)) return SIZES.HEAD_JOINT;
    if (MAJOR_JOINT_INDICES.includes(index)) return SIZES.MAJOR_JOINT;
    return SIZES.MINOR_JOINT;
  }
  
  private getJointColor(index: number): number {
    if (HEAD_JOINT_INDICES.includes(index)) return COLORS.HEAD_COLOR;
    return COLORS.JOINT_BORDER;
  }
  
  /**
   * MÉTODO PRINCIPAL - Atualizar esqueleto com dados de um frame
   */
  updateSkeleton(frame: Skeleton3D): void {
    // Frame vazio = esconder tudo
    if (!frame.landmarks || frame.landmarks.length === 0) {
      this.skeletonGroup.visible = false;
      return;
    }
    
    this.skeletonGroup.visible = true;
    
    // Atualizar posição de cada joint
    for (const landmark of frame.landmarks) {
      const mesh = this.jointMeshes.get(landmark.index);
      if (!mesh) continue;
      
      const position = this.landmarkToPosition(landmark);
      mesh.position.copy(position);
      mesh.visible = landmark.visibility >= VISIBILITY_THRESHOLD;
    }
    
    // Atualizar bones (linhas)
    this.updateBones(frame);
  }
  
  private landmarkToPosition(landmark: Landmark3D): THREE.Vector3 {
    // Preferir world coordinates se disponíveis
    if (landmark.world_x !== null && landmark.world_y !== null && landmark.world_z !== null) {
      return new THREE.Vector3(
        landmark.world_x,
        -landmark.world_y,    // Inverter Y
        -landmark.world_z     // Inverter Z
      );
    }
    
    // Fallback para coordenadas normalizadas
    return new THREE.Vector3(
      (landmark.x - 0.5) * 2,
      -(landmark.y - 0.5) * 2,
      -landmark.z * 2
    );
  }
  
  private updateBones(frame: Skeleton3D): void {
    // Remover linhas antigas
    if (this.boneLines) {
      this.skeletonGroup.remove(this.boneLines);
      this.boneLines.geometry.dispose();
    }
    
    // Criar novas linhas
    const points: number[] = [];
    
    for (const bone of frame.bones) {
      const startLandmark = frame.landmarks.find(l => l.index === bone.start_index);
      const endLandmark = frame.landmarks.find(l => l.index === bone.end_index);
      
      if (!startLandmark || !endLandmark) continue;
      if (startLandmark.visibility < VISIBILITY_THRESHOLD) continue;
      if (endLandmark.visibility < VISIBILITY_THRESHOLD) continue;
      
      const start = this.landmarkToPosition(startLandmark);
      const end = this.landmarkToPosition(endLandmark);
      
      points.push(start.x, start.y, start.z);
      points.push(end.x, end.y, end.z);
    }
    
    if (points.length === 0) return;
    
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(points, 3));
    
    const material = new THREE.LineBasicMaterial({
      color: COLORS.SKELETON_LINE,
      linewidth: SIZES.BONE_WIDTH,
    });
    
    this.boneLines = new THREE.LineSegments(geometry, material);
    this.skeletonGroup.add(this.boneLines);
  }
  
  private animate(): void {
    requestAnimationFrame(() => this.animate());
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
  
  private onResize(container: HTMLElement): void {
    const width = container.clientWidth;
    const height = container.clientHeight;
    
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }
  
  /**
   * Reset da câmera para posição inicial
   */
  resetCamera(): void {
    this.camera.position.set(0, 0, 2.5);
    this.controls.reset();
  }
  
  /**
   * Limpar recursos
   */
  dispose(): void {
    this.renderer.dispose();
    this.jointMeshes.forEach(mesh => {
      mesh.geometry.dispose();
      (mesh.material as THREE.Material).dispose();
    });
    if (this.boneLines) {
      this.boneLines.geometry.dispose();
      (this.boneLines.material as THREE.Material).dispose();
    }
  }
}

// =============================================================================
// PLAYER DE ANIMAÇÃO
// =============================================================================

export class SkeletonAnimationPlayer {
  private renderer: AthlifyrSkeletonRenderer;
  private frames: Skeleton3D[];
  private fps: number;
  
  private currentFrameIndex: number = 0;
  private isPlaying: boolean = false;
  private lastFrameTime: number = 0;
  private animationId: number | null = null;
  
  // Callbacks
  public onFrameChange?: (frameIndex: number, totalFrames: number) => void;
  
  constructor(
    container: HTMLElement,
    frames: Skeleton3D[],
    fps: number = 30
  ) {
    this.renderer = new AthlifyrSkeletonRenderer(container);
    this.frames = frames;
    this.fps = fps;
    
    // Mostrar primeiro frame
    if (frames.length > 0) {
      this.renderer.updateSkeleton(frames[0]);
    }
  }
  
  play(): void {
    if (this.isPlaying || this.frames.length === 0) return;
    
    this.isPlaying = true;
    this.lastFrameTime = performance.now();
    this.tick();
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
    this.seekToFrame(0);
  }
  
  seekToFrame(index: number): void {
    this.currentFrameIndex = Math.max(0, Math.min(index, this.frames.length - 1));
    this.renderer.updateSkeleton(this.frames[this.currentFrameIndex]);
    this.notifyFrameChange();
  }
  
  seekToPercent(percent: number): void {
    const index = Math.floor((percent / 100) * (this.frames.length - 1));
    this.seekToFrame(index);
  }
  
  setSpeed(multiplier: number): void {
    this.fps = 30 * multiplier;
  }
  
  private tick(): void {
    if (!this.isPlaying) return;
    
    const now = performance.now();
    const elapsed = now - this.lastFrameTime;
    const frameInterval = 1000 / this.fps;
    
    if (elapsed >= frameInterval) {
      this.currentFrameIndex++;
      
      if (this.currentFrameIndex >= this.frames.length) {
        this.currentFrameIndex = 0; // Loop
      }
      
      this.renderer.updateSkeleton(this.frames[this.currentFrameIndex]);
      this.notifyFrameChange();
      
      this.lastFrameTime = now - (elapsed % frameInterval);
    }
    
    this.animationId = requestAnimationFrame(() => this.tick());
  }
  
  private notifyFrameChange(): void {
    if (this.onFrameChange) {
      this.onFrameChange(this.currentFrameIndex, this.frames.length);
    }
  }
  
  // Getters
  get totalFrames(): number { return this.frames.length; }
  get currentFrame(): number { return this.currentFrameIndex; }
  get playing(): boolean { return this.isPlaying; }
  get progress(): number { 
    return this.frames.length > 0 
      ? (this.currentFrameIndex / (this.frames.length - 1)) * 100 
      : 0; 
  }
  
  dispose(): void {
    this.stop();
    this.renderer.dispose();
  }
}

// =============================================================================
// EXEMPLO DE USO
// =============================================================================

/*
// 1. Chamar a API
const formData = new FormData();
formData.append('video', videoFile);

const response = await fetch('https://api.athlifyr.com/analyze/body', {
  method: 'POST',
  body: formData,
});

const data: BodyAnalysisResponse = await response.json();

// 2. Criar player
const container = document.getElementById('skeleton-3d')!;
const player = new SkeletonAnimationPlayer(
  container,
  data.skeleton_frames,
  30 // fps
);

// 3. Callbacks opcionais
player.onFrameChange = (current, total) => {
  document.getElementById('progress')!.textContent = `${current}/${total}`;
};

// 4. Controlos
document.getElementById('play')!.onclick = () => player.play();
document.getElementById('pause')!.onclick = () => player.pause();
document.getElementById('stop')!.onclick = () => player.stop();

// 5. Slider
const slider = document.getElementById('slider') as HTMLInputElement;
slider.oninput = () => player.seekToPercent(parseInt(slider.value));

// 6. Cleanup quando sair da página
window.onbeforeunload = () => player.dispose();
*/
