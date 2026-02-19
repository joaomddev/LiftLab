/**
 * Athlifyr 3D Skeleton Viewer - React Component
 * 
 * Componente React pronto a usar para mostrar o esqueleto 3D
 * 
 * INSTALAÇÃO:
 * npm install three @types/three
 * 
 * USO:
 * <SkeletonViewer3D videoFile={file} apiUrl="https://api.athlifyr.com" />
 */

import React, { useEffect, useRef, useState, useCallback } from 'react';

// =============================================================================
// TIPOS
// =============================================================================

interface Landmark3D {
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

interface SkeletonBone {
  start_index: number;
  end_index: number;
  start_name: string;
  end_name: string;
}

interface Skeleton3D {
  landmarks: Landmark3D[];
  bones: SkeletonBone[];
  frame_width: number;
  frame_height: number;
}

interface BodyAnalysisResponse {
  success: boolean;
  message: string;
  video_url: string;
  frames_processed: number;
  frames_with_pose: number;
  pose_detection_rate: number;
  duration_sec: number;
  skeleton_frames: Skeleton3D[];
  average_angles?: Record<string, number>;
}

interface SkeletonViewer3DProps {
  videoFile: File;
  apiUrl: string;
  onAnalysisComplete?: (data: BodyAnalysisResponse) => void;
  onError?: (error: Error) => void;
}

// =============================================================================
// COMPONENTE PRINCIPAL
// =============================================================================

export const SkeletonViewer3D: React.FC<SkeletonViewer3DProps> = ({
  videoFile,
  apiUrl,
  onAnalysisComplete,
  onError,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState(0);
  
  const [frames, setFrames] = useState<Skeleton3D[]>([]);
  const [currentFrame, setCurrentFrame] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [fps, setFps] = useState(30);
  
  const animationRef = useRef<number | null>(null);
  const lastFrameTimeRef = useRef(0);
  
  // -------------------------------------------------------------------------
  // CHAMAR API
  // -------------------------------------------------------------------------
  
  useEffect(() => {
    const analyzeVideo = async () => {
      setLoading(true);
      setError(null);
      
      try {
        const formData = new FormData();
        formData.append('video', videoFile);
        formData.append('show_angles', 'true');
        
        const response = await fetch(`${apiUrl}/analyze/body`, {
          method: 'POST',
          body: formData,
        });
        
        if (!response.ok) {
          throw new Error(`API error: ${response.status}`);
        }
        
        const data: BodyAnalysisResponse = await response.json();
        
        if (!data.success) {
          throw new Error(data.message || 'Analysis failed');
        }
        
        setFrames(data.skeleton_frames);
        setFps(30); // Assumir 30fps por defeito
        
        if (onAnalysisComplete) {
          onAnalysisComplete(data);
        }
        
      } catch (err) {
        const error = err instanceof Error ? err : new Error('Unknown error');
        setError(error.message);
        if (onError) {
          onError(error);
        }
      } finally {
        setLoading(false);
      }
    };
    
    analyzeVideo();
  }, [videoFile, apiUrl, onAnalysisComplete, onError]);
  
  // -------------------------------------------------------------------------
  // ANIMAÇÃO
  // -------------------------------------------------------------------------
  
  const tick = useCallback(() => {
    if (!isPlaying || frames.length === 0) return;
    
    const now = performance.now();
    const elapsed = now - lastFrameTimeRef.current;
    const frameInterval = 1000 / fps;
    
    if (elapsed >= frameInterval) {
      setCurrentFrame(prev => {
        const next = prev + 1;
        return next >= frames.length ? 0 : next;
      });
      lastFrameTimeRef.current = now - (elapsed % frameInterval);
    }
    
    animationRef.current = requestAnimationFrame(tick);
  }, [isPlaying, frames.length, fps]);
  
  useEffect(() => {
    if (isPlaying) {
      lastFrameTimeRef.current = performance.now();
      animationRef.current = requestAnimationFrame(tick);
    } else {
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
    }
    
    return () => {
      if (animationRef.current) {
        cancelAnimationFrame(animationRef.current);
      }
    };
  }, [isPlaying, tick]);
  
  // Atualizar progresso
  useEffect(() => {
    if (frames.length > 0) {
      setProgress((currentFrame / (frames.length - 1)) * 100);
    }
  }, [currentFrame, frames.length]);
  
  // -------------------------------------------------------------------------
  // DESENHAR NO CANVAS (2D simples para este exemplo)
  // -------------------------------------------------------------------------
  
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || frames.length === 0) return;
    
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    
    const frame = frames[currentFrame];
    if (!frame || frame.landmarks.length === 0) {
      // Frame sem pose - limpar canvas
      ctx.fillStyle = '#1a1a2e';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = '#666';
      ctx.font = '16px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Pose não detectada neste frame', canvas.width / 2, canvas.height / 2);
      return;
    }
    
    // Limpar canvas
    ctx.fillStyle = '#1a1a2e';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    
    // Função para converter coordenadas
    const toCanvasCoords = (landmark: Landmark3D): [number, number] => {
      return [
        landmark.x * canvas.width,
        landmark.y * canvas.height,
      ];
    };
    
    // Desenhar bones
    ctx.strokeStyle = '#39ff14';
    ctx.lineWidth = 3;
    ctx.lineCap = 'round';
    
    for (const bone of frame.bones) {
      const start = frame.landmarks.find(l => l.index === bone.start_index);
      const end = frame.landmarks.find(l => l.index === bone.end_index);
      
      if (!start || !end) continue;
      if (start.visibility < 0.5 || end.visibility < 0.5) continue;
      
      const [x1, y1] = toCanvasCoords(start);
      const [x2, y2] = toCanvasCoords(end);
      
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }
    
    // Desenhar joints
    for (const landmark of frame.landmarks) {
      if (landmark.visibility < 0.5) continue;
      
      const [x, y] = toCanvasCoords(landmark);
      const radius = landmark.index <= 10 ? 4 : (landmark.index <= 26 ? 8 : 6);
      
      // Borda amarela
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = '#ffff00';
      ctx.fill();
      
      // Centro preto
      ctx.beginPath();
      ctx.arc(x, y, radius * 0.6, 0, Math.PI * 2);
      ctx.fillStyle = '#000';
      ctx.fill();
    }
    
  }, [currentFrame, frames]);
  
  // -------------------------------------------------------------------------
  // CONTROLOS
  // -------------------------------------------------------------------------
  
  const handlePlayPause = () => setIsPlaying(!isPlaying);
  const handleStop = () => {
    setIsPlaying(false);
    setCurrentFrame(0);
  };
  const handleSliderChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const value = parseInt(e.target.value);
    setCurrentFrame(value);
    setIsPlaying(false);
  };
  
  // -------------------------------------------------------------------------
  // RENDER
  // -------------------------------------------------------------------------
  
  if (loading) {
    return (
      <div style={styles.container}>
        <div style={styles.loading}>
          <div style={styles.spinner} />
          <p>A processar vídeo...</p>
        </div>
      </div>
    );
  }
  
  if (error) {
    return (
      <div style={styles.container}>
        <div style={styles.error}>
          <p>❌ Erro: {error}</p>
        </div>
      </div>
    );
  }
  
  return (
    <div style={styles.container} ref={containerRef}>
      <canvas
        ref={canvasRef}
        width={640}
        height={480}
        style={styles.canvas}
      />
      
      <div style={styles.controls}>
        <button onClick={handlePlayPause} style={styles.button}>
          {isPlaying ? '⏸️ Pause' : '▶️ Play'}
        </button>
        <button onClick={handleStop} style={styles.button}>
          ⏹️ Stop
        </button>
        
        <input
          type="range"
          min={0}
          max={Math.max(0, frames.length - 1)}
          value={currentFrame}
          onChange={handleSliderChange}
          style={styles.slider}
        />
        
        <span style={styles.frameInfo}>
          Frame {currentFrame + 1} / {frames.length}
        </span>
      </div>
      
      <div style={styles.info}>
        <p>🎯 Pose detectada em {Math.round(progress)}% do vídeo</p>
      </div>
    </div>
  );
};

// =============================================================================
// ESTILOS
// =============================================================================

const styles: Record<string, React.CSSProperties> = {
  container: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'center',
    padding: '20px',
    backgroundColor: '#1a1a2e',
    borderRadius: '12px',
    color: 'white',
  },
  canvas: {
    borderRadius: '8px',
    boxShadow: '0 4px 20px rgba(0,0,0,0.5)',
  },
  controls: {
    display: 'flex',
    alignItems: 'center',
    gap: '12px',
    marginTop: '16px',
    flexWrap: 'wrap',
    justifyContent: 'center',
  },
  button: {
    padding: '8px 16px',
    fontSize: '14px',
    borderRadius: '6px',
    border: 'none',
    backgroundColor: '#f5c356',
    color: '#1a1a2e',
    cursor: 'pointer',
    fontWeight: 'bold',
  },
  slider: {
    width: '200px',
    accentColor: '#f5c356',
  },
  frameInfo: {
    fontSize: '14px',
    color: '#aaa',
    minWidth: '120px',
    textAlign: 'center',
  },
  info: {
    marginTop: '12px',
    fontSize: '14px',
    color: '#888',
  },
  loading: {
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'center',
    gap: '16px',
  },
  spinner: {
    width: '40px',
    height: '40px',
    border: '4px solid #333',
    borderTop: '4px solid #f5c356',
    borderRadius: '50%',
    animation: 'spin 1s linear infinite',
  },
  error: {
    padding: '20px',
    color: '#ff6b6b',
  },
};

// =============================================================================
// EXEMPLO DE USO
// =============================================================================

/*
import { SkeletonViewer3D } from './SkeletonViewer3D';

function App() {
  const [videoFile, setVideoFile] = useState<File | null>(null);
  
  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) setVideoFile(file);
  };
  
  return (
    <div>
      <input type="file" accept="video/*" onChange={handleFileChange} />
      
      {videoFile && (
        <SkeletonViewer3D
          videoFile={videoFile}
          apiUrl="https://barbell-path-tracker-production.up.railway.app"
          onAnalysisComplete={(data) => console.log('Done!', data)}
          onError={(error) => console.error('Error:', error)}
        />
      )}
    </div>
  );
}
*/

export default SkeletonViewer3D;
