import React, { useRef, useState, useEffect, useCallback } from 'react';
import * as tf from '@tensorflow/tfjs';
import * as cocoSsd from '@tensorflow-models/coco-ssd';
import {
  Camera,
  CameraOff,
  Volume2,
  VolumeX,
  Square,
  Download,
  Play,
  Loader2,
  Plus,
  X,
  Sparkles,
  RotateCcw,
} from 'lucide-react';

const DEFAULT_OPEN_VOCAB_LABELS = [
  "rubik's cube",
  'pen',
  'pencil',
  'watch',
  'eyeglasses',
  'sunglasses',
  'headphones',
  'earbuds',
  'wallet',
  'keys',
  'coffee mug',
  'water bottle',
  'notebook',
  'charger',
  'usb drive',
  'game controller',
  'marker',
  'calculator',
  'toy',
  'box',
  'shoe',
  'hat',
  'ring',
  'card',
  'stapler',
  'flashlight',
  'camera',
  'speaker',
  'lamp',
];

const IGNORED_PERSON_TERMS = new Set([
  'person',
  'people',
  'human',
  'man',
  'woman',
  'boy',
  'girl',
  'child',
  'baby',
  'pedestrian',
  'face',
  'human face',
  'crowd',
]);

function isPersonLabel(label) {
  const normalized = String(label || '').trim().toLowerCase();
  if (!normalized) return true;
  if (IGNORED_PERSON_TERMS.has(normalized)) return true;
  return /\b(person|people|human|man|woman|boy|girl|child|baby|pedestrian)\b/i.test(normalized);
}

function drawBoundingBoxes(ctx, items) {
  items.forEach((prediction) => {
    const [x, y, width, height] = prediction.bbox;
    const isOpenVocab = prediction.source === 'open-vocab';
    const color = isOpenVocab ? '#d946ef' : '#00f3ff';

    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.strokeRect(x, y, width, height);

    const label = `${prediction.class} (${Math.round(prediction.score * 100)}%)`;
    ctx.font = 'bold 15px Inter, sans-serif';
    const textWidth = ctx.measureText(label).width;
    const labelY = y > 24 ? y - 24 : y;

    ctx.fillStyle = color;
    ctx.fillRect(x, labelY, textWidth + 12, 22);
    ctx.fillStyle = isOpenVocab ? '#ffffff' : '#000000';
    ctx.fillText(label, x + 6, labelY + 16);
  });
}

const Detector = ({ onDetection, onSnapshot }) => {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const offscreenCanvasRef = useRef(null);

  const [model, setModel] = useState(null);
  const [loading, setLoading] = useState(true);
  const [isDetecting, setIsDetecting] = useState(false);
  const [isCameraActive, setIsCameraActive] = useState(false);
  const [voiceEnabled, setVoiceEnabled] = useState(true);
  const [status, setStatus] = useState('Initializing AI...');
  const [detections, setDetections] = useState([]);

  // Open-Vocabulary ("Detect Everything") worker state
  const [openVocabEnabled, setOpenVocabEnabled] = useState(true);
  const [openVocabStatus, setOpenVocabStatus] = useState('loading'); // loading | ready | error
  const [openVocabProgress, setOpenVocabProgress] = useState(0);
  const [openVocabBackend, setOpenVocabBackend] = useState('');
  const [targetLabels, setTargetLabels] = useState(DEFAULT_OPEN_VOCAB_LABELS);
  const [customLabelInput, setCustomLabelInput] = useState('');

  const lastSpokenRef = useRef({});
  const rafIdRef = useRef(null);
  const onDetectionRef = useRef(onDetection);
  const voiceEnabledRef = useRef(voiceEnabled);
  const targetLabelsRef = useRef(targetLabels);
  const openVocabEnabledRef = useRef(openVocabEnabled);
  const openVocabWorkerRef = useRef(null);
  const openVocabInFlightRef = useRef(false);
  const openVocabReadyRef = useRef(false);
  const openVocabDetectionsRef = useRef({ items: [], timestamp: 0 });

  useEffect(() => {
    onDetectionRef.current = onDetection;
  }, [onDetection]);

  useEffect(() => {
    voiceEnabledRef.current = voiceEnabled;
  }, [voiceEnabled]);

  useEffect(() => {
    targetLabelsRef.current = targetLabels;
  }, [targetLabels]);

  useEffect(() => {
    openVocabEnabledRef.current = openVocabEnabled;
    if (!openVocabEnabled) {
      openVocabDetectionsRef.current = { items: [], timestamp: 0 };
    }
  }, [openVocabEnabled]);

  // Speak Detection (things only)
  const speak = useCallback((text) => {
    if (!voiceEnabledRef.current) return;
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    const now = Date.now();
    if (lastSpokenRef.current[text] && now - lastSpokenRef.current[text] < 3000) return;

    try {
      const utterance = new SpeechSynthesisUtterance(text);
      window.speechSynthesis.speak(utterance);
      lastSpokenRef.current[text] = now;
    } catch (err) {
      console.warn('Speech synthesis error:', err);
    }
  }, []);

  // Load Fast COCO-SSD Model (upgraded to mobilenet_v2 backbone)
  useEffect(() => {
    let mounted = true;
    const loadModel = async () => {
      try {
        setStatus('Loading Object AI...');
        await tf.ready();
        const loadedModel = await cocoSsd.load({ base: 'mobilenet_v2' });
        if (!mounted) return;
        setModel(loadedModel);
        setLoading(false);
        setStatus('Ready');
      } catch (err) {
        console.error('COCO-SSD load error, falling back:', err);
        try {
          const fallbackModel = await cocoSsd.load();
          if (!mounted) return;
          setModel(fallbackModel);
          setLoading(false);
          setStatus('Ready');
        } catch (fallbackErr) {
          console.error('Model load error:', fallbackErr);
          if (mounted) {
            setLoading(false);
            setStatus('Failed to load model');
          }
        }
      }
    };
    loadModel();
    return () => {
      mounted = false;
    };
  }, []);

  // Initialize Open-Vocabulary Worker ("Detect Everything")
  useEffect(() => {
    const worker = new Worker(new URL('../workers/openVocabWorker.js', import.meta.url), {
      type: 'module',
    });
    openVocabWorkerRef.current = worker;

    worker.onmessage = (event) => {
      const data = event.data || {};
      if (data.type === 'status') {
        if (data.status === 'loading') {
          setOpenVocabStatus('loading');
          if (typeof data.progress === 'number') {
            setOpenVocabProgress(data.progress);
          }
        } else if (data.status === 'ready') {
          openVocabReadyRef.current = true;
          setOpenVocabStatus('ready');
          setOpenVocabProgress(100);
          setOpenVocabBackend(data.backend || 'wasm');
        } else if (data.status === 'error') {
          openVocabReadyRef.current = false;
          setOpenVocabStatus('error');
        }
      } else if (data.type === 'detections') {
        openVocabInFlightRef.current = false;
        const video = videoRef.current;
        const vw = video?.videoWidth || 640;
        const vh = video?.videoHeight || 480;

        const mapped = (data.detections || [])
          .filter((d) => d && !isPersonLabel(d.class))
          .map((d) => {
            const xmin = Math.max(0, d.boxPct.xmin * vw);
            const ymin = Math.max(0, d.boxPct.ymin * vh);
            const xmax = Math.min(vw, d.boxPct.xmax * vw);
            const ymax = Math.min(vh, d.boxPct.ymax * vh);
            return {
              class: d.class,
              score: d.score,
              bbox: [xmin, ymin, Math.max(4, xmax - xmin), Math.max(4, ymax - ymin)],
              source: 'open-vocab',
            };
          });

        openVocabDetectionsRef.current = {
          items: mapped,
          timestamp: Date.now(),
        };

        if (mapped.length > 0) {
          onDetectionRef.current?.(mapped);
          mapped.forEach((p) => speak(`${p.class} detected`));
        }
      }
    };

    worker.onerror = (err) => {
      console.error('Open-vocab worker error:', err);
      openVocabInFlightRef.current = false;
      setOpenVocabStatus('error');
    };

    worker.postMessage({ type: 'init' });

    return () => {
      openVocabReadyRef.current = false;
      openVocabInFlightRef.current = false;
      worker.terminate();
      openVocabWorkerRef.current = null;
    };
  }, [speak]);

  // Cleanup camera stream on unmount
  useEffect(() => {
    const video = videoRef.current;
    return () => {
      const stream = video?.srcObject;
      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  // Toggle Camera
  const toggleCamera = async () => {
    if (isCameraActive) {
      const stream = videoRef.current?.srcObject;
      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
      }
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
      openVocabDetectionsRef.current = { items: [], timestamp: 0 };
      setIsCameraActive(false);
      setIsDetecting(false);
      setDetections([]);
      setStatus(model ? 'Camera Idle' : 'Loading Object AI...');
    } else {
      try {
        setStatus('Accessing Camera...');
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => {});
        }
        setIsCameraActive(true);
        setIsDetecting(true);
        setStatus(model ? 'Live Detecting Objects...' : 'Camera Active (Loading AI...)');
      } catch (err) {
        console.error('Camera error:', err);
        setStatus('Camera access denied');
      }
    }
  };

  const dispatchOpenVocabFrame = useCallback((video) => {
    if (
      !openVocabEnabledRef.current ||
      !openVocabReadyRef.current ||
      openVocabInFlightRef.current ||
      !openVocabWorkerRef.current
    ) {
      return;
    }

    const labels = targetLabelsRef.current.filter((l) => !isPersonLabel(l));
    if (labels.length === 0) return;

    const maxWidth = 480;
    const scale = video.videoWidth > maxWidth ? maxWidth / video.videoWidth : 1;
    const targetW = Math.max(64, Math.round(video.videoWidth * scale));
    const targetH = Math.max(64, Math.round(video.videoHeight * scale));

    if (!offscreenCanvasRef.current) {
      offscreenCanvasRef.current = document.createElement('canvas');
    }
    const offCanvas = offscreenCanvasRef.current;
    offCanvas.width = targetW;
    offCanvas.height = targetH;

    const offCtx = offCanvas.getContext('2d', { willReadFrequently: true });
    if (!offCtx) return;

    offCtx.drawImage(video, 0, 0, targetW, targetH);
    const imgData = offCtx.getImageData(0, 0, targetW, targetH);

    openVocabInFlightRef.current = true;
    openVocabWorkerRef.current.postMessage(
      {
        type: 'detect',
        payload: {
          buffer: imgData.data.buffer,
          width: targetW,
          height: targetH,
          labels,
          threshold: 0.12,
        },
      },
      [imgData.data.buffer]
    );
  }, []);

  const displayStatus =
    model && isCameraActive && isDetecting ? 'Live Detecting (Things Only)...' : status;

  // Continuous Live Detection Loop
  useEffect(() => {
    if (!isDetecting || !model || !isCameraActive) {
      if (rafIdRef.current) {
        cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
      const canvas = canvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext('2d');
        ctx?.clearRect(0, 0, canvas.width, canvas.height);
      }
      openVocabDetectionsRef.current = { items: [], timestamp: 0 };
      return;
    }

    let cancelled = false;
    let inFlight = false;

    const loop = async () => {
      if (cancelled) return;

      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (
        !inFlight &&
        video &&
        canvas &&
        video.readyState >= 2 &&
        video.videoWidth > 0 &&
        video.videoHeight > 0
      ) {
        inFlight = true;
        try {
          if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
          }

          // Kick off async open-vocab detection in Web Worker when idle
          dispatchOpenVocabFrame(video);

          // Run fast real-time COCO-SSD on current frame & exclude 'person'
          const rawPredictions = await model.detect(video, 20, 0.35);
          if (cancelled) return;

          const cocoThings = rawPredictions
            .filter((p) => !isPersonLabel(p.class))
            .map((p) => ({ ...p, source: 'coco' }));

          // Merge recent open-vocab predictions (kept up to 2.5s between worker updates)
          const now = Date.now();
          const openVocabThings =
            openVocabEnabledRef.current && now - openVocabDetectionsRef.current.timestamp < 2500
              ? openVocabDetectionsRef.current.items
              : [];

          const combined = [...cocoThings, ...openVocabThings];
          setDetections(combined);

          if (cocoThings.length > 0) {
            onDetectionRef.current?.(cocoThings);
            cocoThings.forEach((p) => speak(`${p.class} detected`));
          }

          const ctx = canvas.getContext('2d');
          if (ctx) {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            drawBoundingBoxes(ctx, combined);
          }
        } catch (err) {
          console.error('Detection frame error:', err);
        } finally {
          inFlight = false;
        }
      }

      if (!cancelled) {
        rafIdRef.current = requestAnimationFrame(loop);
      }
    };

    rafIdRef.current = requestAnimationFrame(loop);

    return () => {
      cancelled = true;
      if (rafIdRef.current) {
        cancelAnimationFrame(rafIdRef.current);
        rafIdRef.current = null;
      }
    };
  }, [isDetecting, model, isCameraActive, speak, dispatchOpenVocabFrame]);

  const handleAddCustomLabel = (e) => {
    e.preventDefault();
    const cleaned = customLabelInput.trim().toLowerCase();
    if (!cleaned || isPersonLabel(cleaned)) {
      setCustomLabelInput('');
      return;
    }
    setTargetLabels((prev) => (prev.includes(cleaned) ? prev : [cleaned, ...prev]));
    setCustomLabelInput('');
  };

  const handleRemoveLabel = (labelToRemove) => {
    setTargetLabels((prev) => prev.filter((l) => l !== labelToRemove));
  };

  const captureSnapshot = () => {
    if (!isCameraActive || !videoRef.current) return;
    const canvas = document.createElement('canvas');
    canvas.width = videoRef.current.videoWidth;
    canvas.height = videoRef.current.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(videoRef.current, 0, 0);
    drawBoundingBoxes(ctx, detections);

    const dataUrl = canvas.toDataURL('image/png');
    onSnapshot(dataUrl);
  };

  return (
    <div className="flex flex-col items-center w-full max-w-4xl mx-auto">
      {/* Video Container */}
      <div className="relative w-full aspect-video glass-card overflow-hidden neon-border-cyan mb-6">
        {loading && (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-black/80 z-20">
            <Loader2 className="w-12 h-12 text-neon-cyan animate-spin mb-4" />
            <p className="text-neon-cyan font-mono animate-pulse">{displayStatus}</p>
          </div>
        )}

        <video
          ref={videoRef}
          autoPlay
          muted
          playsInline
          className="absolute inset-0 w-full h-full object-contain"
        />

        <canvas
          ref={canvasRef}
          width="640"
          height="480"
          className="absolute inset-0 w-full h-full object-contain pointer-events-none z-10"
        />

        {!isCameraActive && !loading && (
          <div className="absolute inset-0 flex items-center justify-center bg-black/60">
            <p className="text-gray-400 text-lg">Camera is currently inactive</p>
          </div>
        )}

        {/* Status Badge */}
        <div className="absolute top-4 left-4 z-20 flex items-center gap-2 bg-black/60 backdrop-blur-md px-3 py-1 rounded-full border border-white/20">
          <div className={`w-2 h-2 rounded-full ${isDetecting ? 'bg-green-500 animate-pulse' : 'bg-red-500'}`} />
          <span className="text-xs font-mono uppercase tracking-wider">{displayStatus}</span>
        </div>

        {/* Open-Vocab AI Badge */}
        <div className="absolute top-4 right-4 z-20 flex items-center gap-2 bg-black/60 backdrop-blur-md px-3 py-1 rounded-full border border-white/20">
          <Sparkles size={12} className="text-neon-purple" />
          <span className="text-[11px] font-mono text-gray-200">
            {!openVocabEnabled
              ? 'Open-Vocab Off'
              : openVocabStatus === 'ready'
              ? `Everything AI (${openVocabBackend})`
              : openVocabStatus === 'error'
              ? 'Everything AI Unavailable'
              : `Loading Everything AI ${openVocabProgress}%`}
          </span>
        </div>
      </div>

      {/* Controls */}
      <div className="flex flex-wrap justify-center gap-4 mb-6">
        <button
          onClick={toggleCamera}
          className={`flex items-center gap-2 ${isCameraActive ? 'btn-secondary shadow-neon-purple' : 'btn-primary shadow-neon-cyan'}`}
        >
          {isCameraActive ? <CameraOff size={20} /> : <Camera size={20} />}
          {isCameraActive ? 'Stop Camera' : 'Start Camera'}
        </button>

        <button
          onClick={() => {
            if (!isCameraActive) return;
            const nextDetecting = !isDetecting;
            setIsDetecting(nextDetecting);
            if (!nextDetecting) {
              setDetections([]);
            }
            setStatus(nextDetecting ? (model ? 'Live Detecting Objects...' : 'Waiting for AI...') : 'Detection Paused');
          }}
          disabled={!isCameraActive}
          className={`flex items-center gap-2 px-6 py-3 rounded-full font-bold transition-all ${
            isDetecting
              ? 'bg-red-500/20 text-red-500 border border-red-500 shadow-[0_0_10px_rgba(239,68,68,0.5)]'
              : 'border border-neon-cyan text-neon-cyan hover:bg-neon-cyan/10'
          } ${!isCameraActive && 'opacity-50 cursor-not-allowed'}`}
        >
          {isDetecting ? <Square size={20} /> : <Play size={20} />}
          {isDetecting ? 'Stop Detection' : 'Start Detection'}
        </button>

        <button
          onClick={() => setOpenVocabEnabled((v) => !v)}
          className={`flex items-center gap-2 px-4 py-3 rounded-full border transition-all text-sm font-semibold ${
            openVocabEnabled
              ? 'text-neon-purple border-neon-purple bg-neon-purple/10'
              : 'text-gray-400 border-white/20'
          }`}
          title="Toggle Open-Vocabulary Everything AI (Rubik's cube, pens, gadgets, etc.)"
        >
          <Sparkles size={18} />
          Detect Everything
        </button>

        <button
          onClick={() => setVoiceEnabled(!voiceEnabled)}
          className={`p-3 rounded-full border border-white/20 transition-all ${voiceEnabled ? 'text-neon-cyan border-neon-cyan bg-neon-cyan/10' : 'text-gray-400'}`}
          title="Toggle Voice Alerts"
        >
          {voiceEnabled ? <Volume2 size={24} /> : <VolumeX size={24} />}
        </button>

        <button
          onClick={captureSnapshot}
          disabled={!isCameraActive}
          className="p-3 rounded-full border border-white/20 text-white hover:border-white transition-all disabled:opacity-50"
          title="Capture Snapshot"
        >
          <Download size={24} />
        </button>
      </div>

      {/* Custom Object Targets (No Persons) */}
      <div className="w-full glass p-4 mb-10">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div className="flex items-center gap-2">
            <Sparkles size={16} className="text-neon-purple" />
            <span className="text-xs font-mono uppercase tracking-wider text-gray-300">
              Objects Being Detected (Persons Excluded)
            </span>
          </div>
          <button
            onClick={() => setTargetLabels(DEFAULT_OPEN_VOCAB_LABELS)}
            className="text-xs font-mono text-gray-400 hover:text-neon-cyan flex items-center gap-1"
            title="Reset object list"
          >
            <RotateCcw size={12} /> Reset
          </button>
        </div>

        <form onSubmit={handleAddCustomLabel} className="flex gap-2 mb-3">
          <input
            type="text"
            value={customLabelInput}
            onChange={(e) => setCustomLabelInput(e.target.value)}
            placeholder="Add any thing to detect (e.g. rubik's cube, earbuds, key, controller)..."
            className="flex-1 bg-black/40 border border-white/15 rounded-xl px-4 py-2 text-sm text-white placeholder-gray-500 focus:outline-none focus:border-neon-purple"
          />
          <button
            type="submit"
            className="px-4 py-2 rounded-xl bg-neon-purple text-white font-bold text-sm flex items-center gap-1 hover:opacity-90 transition-opacity"
          >
            <Plus size={16} /> Add
          </button>
        </form>

        <div className="flex flex-wrap gap-1.5 max-h-24 overflow-y-auto">
          {targetLabels.map((label) => (
            <span
              key={label}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full text-xs bg-white/5 border border-white/10 text-gray-300"
            >
              {label}
              <button
                type="button"
                onClick={() => handleRemoveLabel(label)}
                className="text-gray-500 hover:text-red-400"
                aria-label={`Remove ${label}`}
              >
                <X size={12} />
              </button>
            </span>
          ))}
        </div>
      </div>
    </div>
  );
};

export default Detector;
