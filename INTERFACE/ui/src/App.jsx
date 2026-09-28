import { useState } from 'react';

export default function App() {
  const [v, setV] = useState('m');
  const [sz, setSz] = useState(9);
  const [km, setKm] = useState(6.5);
  const [cl, setCl] = useState('b');
  const [bS, setBs] = useState([]);
  const [aiT, setAiT] = useState(false);
  const [hQ, setHq] = useState([]);

  const startGame = () => {
    setBs(Array(sz * sz).fill(null));
    setHq([]);
    setV('g');
  };

  const processClick = async (i) => {
    if (aiT) return;
    const r = Math.floor(i / sz);
    const c = i % sz;
    
    setAiT(true);
    if (window.pywebview) {
      try {
        const res = await window.pywebview.api.processClick(r, c);
        if (res.err === 0) {
          setBs(res.b);
        }
      } catch (e) {}
    }
    setAiT(false);
  };

  const playMove = (i) => {
    if (bS[i] || aiT) return;
    const r = Math.floor(i / sz);
    const c = i % sz;
    const nHq = [...hQ, [r, c]];
    setBs(p => {
      const nB = [...p];
      nB[i] = cl;
      return nB;
    });
    setHq(nHq);
    trigAi(nHq);
  };

  if (v === 'm') {
    return (
      <div className="min-h-screen bg-slate-50 flex flex-col items-center justify-center p-8 text-slate-800">
        <div className="max-w-md w-full bg-white rounded-2xl shadow-xl border border-slate-200 p-10">
          <h1 className="text-4xl font-extrabold mb-8 text-center bg-clip-text text-transparent bg-gradient-to-r from-emerald-500 to-teal-400">
            AtariU Setup
          </h1>
          <div className="flex flex-col gap-6 mb-8">
            <div className="flex flex-col">
              <label className="font-semibold mb-2">Board Size</label>
              <select value={sz} onChange={(e) => setSz(Number(e.target.value))} className="p-3 border rounded-lg bg-slate-50 font-mono outline-none">
                <option value={9}>9 x 9</option>
                <option value={19}>19 x 19</option>
              </select>
            </div>
            <div className="flex flex-col">
              <label className="font-semibold mb-2">Komi</label>
              <input type="number" step="0.5" value={km} onChange={(e) => setKm(Number(e.target.value))} className="p-3 border rounded-lg bg-slate-50 font-mono outline-none" />
            </div>
            <div className="flex flex-col">
              <label className="font-semibold mb-2">Your Color</label>
              <div className="flex gap-4">
                <button onClick={() => setCl('b')} className={`flex-1 p-3 rounded-lg border font-bold ${cl === 'b' ? 'bg-slate-800 text-white' : 'bg-slate-50 text-slate-600'}`}>Black</button>
                <button onClick={() => setCl('w')} className={`flex-1 p-3 rounded-lg border font-bold ${cl === 'w' ? 'bg-slate-200 text-slate-900' : 'bg-slate-50 text-slate-600'}`}>White</button>
              </div>
            </div>
          </div>
          <button onClick={startGame} className="w-full py-4 bg-emerald-500 text-white font-bold text-lg rounded-xl shadow-md">
            Launch Game
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col items-center justify-center p-8 text-slate-800">
      <div className="mb-6 flex gap-6 font-mono bg-white p-4 rounded-xl shadow border border-slate-200 items-center">
        <p>Size: <b>{sz}x{sz}</b></p>
        <p>Komi: <b>{km}</b></p>
        <p>Color: <b>{cl === 'b' ? 'Black' : 'White'}</b></p>
        {aiT && <span className="text-emerald-500 font-bold animate-pulse">AI Thinking...</span>}
      </div>

      <div className="flex flex-col items-center font-bold text-slate-600">
        {/* Column Coordinates (A-T, skipping I) */}
        <div className="flex ml-6 mb-1">
          {Array.from({ length: sz }).map((_, i) => (
            <div key={i} className="w-10 text-center">{String.fromCharCode(65 + (i >= 8 ? i + 1 : i))}</div>
          ))}
        </div>

        <div className="flex">
          {/* Row Coordinates */}
          <div className="flex flex-col mr-2">
            {Array.from({ length: sz }).map((_, i) => (
              <div key={i} className="h-10 flex items-center justify-end w-4">{sz - i}</div>
            ))}
          </div>

          {/* The Board */}
          <div className="bg-[#DCB35C] p-4 shadow-2xl rounded-sm" style={{ display: 'grid', gridTemplateColumns: `repeat(${sz}, 2.5rem)`, gridTemplateRows: `repeat(${sz}, 2.5rem)` }}>
            {bS.map((s, i) => {
              const r = Math.floor(i / sz);
              const c = i % sz;
              return (
                <div key={i} onClick={() => playMove(i)} className="relative flex items-center justify-center cursor-pointer">
                  {/* Grid Lines intersecting in the center */}
                  <div className={`absolute h-[1px] bg-[#5c4a26] ${c === 0 ? 'right-0 w-1/2' : c === sz - 1 ? 'left-0 w-1/2' : 'w-full'}`} />
                  <div className={`absolute w-[1px] bg-[#5c4a26] ${r === 0 ? 'bottom-0 h-1/2' : r === sz - 1 ? 'top-0 h-1/2' : 'h-full'}`} />
                  
                  {/* The Stone */}
                  {s && <div className={`absolute z-10 w-8 h-8 rounded-full shadow-lg ${s === 'b' ? 'bg-slate-900' : 'bg-slate-100'}`} />}
                </div>
              );
            })}
          </div>
        </div>
      </div>

      <button onClick={() => setV('m')} className="mt-8 px-6 py-3 bg-slate-800 text-white font-bold rounded-lg">
        Resign / Menu
      </button>
    </div>
  );
}