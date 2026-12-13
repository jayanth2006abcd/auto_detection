import React, { useState, useCallback, useRef } from 'react';
import { motion } from 'framer-motion';
import { Trash2, Download, History, LayoutPanelLeft } from 'lucide-react';
import Detector from './components/Detector';

function App() {
  const [detectedHistory, setDetectedHistory] = useState([]);
  const [snapshots, setSnapshots] = useState([]);
  const lastLoggedRef = useRef({});

  const handleDetection = useCallback((predictions) => {
    const now = Date.now();
    const timeStr = new Date(now).toLocaleTimeString();

    setDetectedHistory(prev => {
      let updated = [...prev];
      const toAdd = [];

      predictions.forEach(p => {
        const lastTime = lastLoggedRef.current[p.class] || 0;
        if (now - lastTime < 1500) {
          // Update the most recent matching item in place to avoid list flooding
          const idx = updated.findIndex(item => item.class === p.class);
          if (idx !== -1) {
            updated[idx] = { ...updated[idx], score: p.score, time: timeStr };
            return;
          }
        }
        lastLoggedRef.current[p.class] = now;
        toAdd.push({
          id: `${p.class}-${now}-${Math.random().toString(36).slice(2, 7)}`,
          class: p.class,
          score: p.score,
          time: timeStr
        });
      });

      // Keep only last 20 items
      return [...toAdd, ...updated].slice(0, 20);
    });
  }, []);

  const handleSnapshot = useCallback((dataUrl) => {
    setSnapshots(prev => [{
      id: Date.now(),
      url: dataUrl,
      time: new Date().toLocaleTimeString()
    }, ...prev]);
  }, []);

  return (
    <div className="min-h-screen relative overflow-hidden">
      {/* Dynamic Background */}
      <div className="fixed inset-0 z-[-1] bg-[#0a0a0c]">
        <div className="absolute top-[-10%] left-[-10%] w-[40%] h-[40%] bg-blue-900/20 blur-[150px] rounded-full" />
        <div className="absolute bottom-[-10%] right-[-10%] w-[40%] h-[40%] bg-purple-900/20 blur-[150px] rounded-full" />
      </div>

      {/* Main Content */}
      <main className="container mx-auto px-4 pt-12 max-w-7xl">
        <motion.div
          initial={{ opacity: 0, scale: 0.95 }}
          animate={{ opacity: 1, scale: 1 }}
          className="grid grid-cols-1 lg:grid-cols-4 gap-8"
        >
          {/* Left Column: Detector */}
          <div className="lg:col-span-3">
            <header className="mb-10 text-center lg:text-left">
              <h1 className="text-5xl font-black mb-4 tracking-tighter">
                REAL-TIME <span className="text-neon-cyan italic">OBJECT</span> DETECTION
              </h1>
              <p className="text-gray-400 font-mono text-sm border-l-2 border-neon-cyan pl-4">
                    // POWERED BY COMPUTER VISION & TENSORFLOW.JS
              </p>
            </header>

            <Detector onDetection={handleDetection} onSnapshot={handleSnapshot} />
          </div>

          {/* Right Column: Live Feed & Stats */}
          <div className="space-y-6">
            {/* Live Panel */}
            <div className="glass h-[400px] flex flex-col">
              <div className="p-4 border-b border-white/10 flex items-center justify-between">
                <h3 className="font-bold flex items-center gap-2">
                  <History size={18} className="text-neon-cyan" /> LIVE FEED
                </h3>
                <span className="text-[10px] uppercase text-gray-500 font-mono">Real-time stats</span>
              </div>
              <div className="flex-1 overflow-y-auto p-4 space-y-2">
                {detectedHistory.length === 0 ? (
                  <div className="h-full flex items-center justify-center text-gray-600 text-sm italic">
                    No objects detected yet
                  </div>
                ) : (
                  detectedHistory.map(item => (
                    <motion.div
                      key={item.id}
                      initial={{ x: 20, opacity: 0 }}
                      animate={{ x: 0, opacity: 1 }}
                      className="bg-white/5 border border-white/5 p-3 rounded-lg flex justify-between items-center group hover:border-neon-cyan/30 transition-all"
                    >
                      <div>
                        <p className="font-bold text-sm uppercase tracking-wider group-hover:text-neon-cyan transition-colors">{item.class}</p>
                        <p className="text-[10px] text-gray-500">{item.time}</p>
                      </div>
                      <div className="text-right">
                        <span className="text-xs font-mono text-neon-cyan">{Math.round(item.score * 100)}%</span>
                      </div>
                    </motion.div>
                  ))
                )}
              </div>
            </div>

            {/* Gallery Preview */}
            <div className="glass p-4">
              <h3 className="font-bold mb-4 flex items-center gap-2">
                <LayoutPanelLeft size={18} className="text-neon-purple" /> SNAPSHOTS
              </h3>
              <div className="grid grid-cols-2 gap-2">
                {snapshots.slice(0, 4).map(snap => (
                  <motion.div
                    key={snap.id}
                    whileHover={{ scale: 1.05 }}
                    className="aspect-square rounded-lg overflow-hidden border border-white/10 relative group"
                  >
                    <img src={snap.url} alt="Snapshot" className="w-full h-full object-cover" />
                    <div className="absolute inset-0 bg-black/40 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center gap-2">
                      <button onClick={() => window.open(snap.url)} className="p-1 bg-white/20 rounded hover:bg-white/40"><Download size={14} /></button>
                      <button onClick={() => setSnapshots(prev => prev.filter(s => s.id !== snap.id))} className="p-1 bg-red-500/20 rounded hover:bg-red-500/40 text-red-500"><Trash2 size={14} /></button>
                    </div>
                  </motion.div>
                ))}
                {snapshots.length === 0 && (
                  <div className="col-span-2 py-8 text-center text-gray-600 text-xs italic border border-dashed border-white/10 rounded-lg">
                    Empty gallery
                  </div>
                )}
              </div>
            </div>
          </div>
        </motion.div>
      </main>

      <footer className="mt-20 py-10 border-t border-white/5 text-center">
        <p className="text-gray-500 text-sm font-mono">
          DESIGNED & DEVELOPED BY <span className="text-neon-cyan">JAYANTH B</span> &copy; 2026
        </p>
      </footer>
    </div>
  );
}

export default App;
