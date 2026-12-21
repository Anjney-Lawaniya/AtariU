import React, { useState, useEffect } from 'react';
import IntroCinematic from './IntroCinematic';

export default function App() {
  const [currentView, setCurrentView] = useState('intro');
  const [boardSize, setBoardSize] = useState(9);
  const [komiValue, setKomiValue] = useState(6.5);
  const [playerColor, setPlayerColor] = useState(1);
  const [useTimer, setUseTimer] = useState(false);
  const [mainTime, setMainTime] = useState(90);
  const [incrementTime, setIncrementTime] = useState(3);

  const [boardState, setBoardState] = useState([]);
  const [isAtariUThinking, setIsAtariUThinking] = useState(false);
  const [lastMoveIndex, setLastMoveIndex] = useState(-1);

  // Standard Fast Timer: 90 seconds main, 3 second increment
  const [userTime, setUserTime] = useState(90);
  const [atariUTime, setAtariUTime] = useState(90);
  const [gameOver, setGameOver] = useState(false);

  // Single Net Score (Black - White - Komi)
  const [netScore, setNetScore] = useState(0);

  // --- New Features States ---
  const [isHeatmapOpen, setIsHeatmapOpen] = useState(false);
  const [puctScores, setPuctScores] = useState([]);
  const [passData, setPassData] = useState({ visible: false, player: "" });
  const [consecutivePasses, setConsecutivePasses] = useState(0);
  const [netCaptures, setNetCaptures] = useState(0);

  const getBg = () => {
    if (currentView === 'menu') return 'url(/suwa_board.webp)';
    if (currentView === 'play') return 'url(/suwa_board.webp)';
    return 'none';
  };

  const checkStarPoint = (row, col, size) => {
    if (size === 9) return ([2, 6].includes(row) && [2, 6].includes(col)) || (row === 4 && col === 4);
    if (size === 13) return ([3, 9].includes(row) && [3, 9].includes(col)) || (row === 6 && col === 6);
    if (size === 19) return [3, 9, 15].includes(row) && [3, 9, 15].includes(col);
    return false;
  };

  const playStoneSound = () => {
    const audioEl = document.getElementById('stone-sound');
    if (audioEl) {
      audioEl.currentTime = 0;
      audioEl.play().catch(() => { });
    }
  };

  const triggerPassNotification = (playerName) => {
    setPassData({ visible: true, player: playerName });
    const audioEl = document.getElementById('pass-sound');
    if (audioEl) {
      audioEl.currentTime = 0;
      audioEl.play().catch(() => { });
    }
    setTimeout(() => {
      setPassData({ visible: false, player: "" });
    }, 1500);
  };

  const fetchScore = async () => {
    if (window.pywebview) {
      try {
        const response = await window.pywebview.api.getScore();
        const parsedScore = parseFloat(response);
        setNetScore(isNaN(parsedScore) ? 0 : parsedScore);
      } catch (error) {
        setNetScore(0);
      }
    }
  };

  const initializeGame = async () => {
    const safeMain = Math.max(1, Number(mainTime) || 90);
    const safeInc = Math.max(0, Number(incrementTime) || 0);
    setMainTime(safeMain);
    setIncrementTime(safeInc);

    if (window.pywebview) {
      await window.pywebview.api.initGame(boardSize, komiValue);
    }
    setBoardState(Array(boardSize * boardSize).fill(null));
    setUserTime(safeMain);
    setAtariUTime(safeMain);
    setGameOver(false);
    setLastMoveIndex(-1);
    setNetScore(0);
    setPuctScores([]);
    setCurrentView('game');
    setConsecutivePasses(0);
    setNetCaptures(0);

    if (playerColor === 2) {
      setTimeout(() => triggerAtariUTurn(), 50);
    }
  };

  useEffect(() => {
    if (!useTimer || gameOver || currentView !== 'game') return;

    const timerId = setInterval(() => {
      if (isAtariUThinking) {
        setAtariUTime(prev => {
          if (prev <= 1) { setGameOver("AtariU lost on time!"); return 0; }
          return prev - 1;
        });
      } else {
        setUserTime(prev => {
          if (prev <= 1) { setGameOver("You lost on time!"); return 0; }
          return prev - 1;
        });
      }
    }, 1000);

    return () => clearInterval(timerId);
  }, [useTimer, gameOver, currentView, isAtariUThinking]);

  const triggerAtariUTurn = async () => {
    setIsAtariUThinking(true);
    try {
      if (window.pywebview) {
        const c = playerColor === 1 ? 2 : 1;
        const r = await window.pywebview.api.reqMove(-1, -1, 0, c);

        if (r[3] && r[3].length > 0) {
          setPuctScores(r[3]);
        }

        if (r[0] === -3 && r[1] === -3) {
          setGameOver("AtariU Resigned.");
          return;
        }

        if (r[0] === -1 && r[1] === -1) {
          triggerPassNotification("AtariU");
          fetchScore();
          if (useTimer) setAtariUTime(p => p + incrementTime);

          setConsecutivePasses(p => {
            const n = p + 1;
            if (n >= 2) setGameOver("Game Over (Double Pass)");
            return n;
          });
        } else if (r[0] !== -2) {
          const i = (r[0] * boardSize) + r[1];
          const mb = r[2].map(v => v === 1 ? 'b' : (v === 2 ? 'w' : null));
          const cap = r[4] || 0;

          setNetCaptures(p => c === 1 ? p + cap : p - cap);
          setConsecutivePasses(0);
          setBoardState(mb);
          setLastMoveIndex(i);
          playStoneSound();
          fetchScore();
          if (useTimer) setAtariUTime(p => p + incrementTime);
        }
      }
    } catch (e) {
      console.error(e);
    } finally {
      setIsAtariUThinking(false);
    }
  };

  const handlePlayerMove = async (i) => {
    if (boardState[i] || isAtariUThinking || gameOver) return;

    const r = Math.floor(i / boardSize);
    const c = i % boardSize;

    try {
      if (window.pywebview) {
        const resp = await window.pywebview.api.reqMove(r, c, 1, playerColor);

        if (resp[0] !== -2) {
          const mb = resp[2].map(v => v === 1 ? 'b' : (v === 2 ? 'w' : null));
          const cap = resp[4] || 0;

          setNetCaptures(p => playerColor === 1 ? p + cap : p - cap);
          setConsecutivePasses(0);
          setBoardState(mb);
          setLastMoveIndex(i);
          playStoneSound();
          fetchScore();
          if (useTimer) setUserTime(p => p + incrementTime);

          setTimeout(() => triggerAtariUTurn(), 50);
        }
      }
    } catch (e) {
      console.error(e);
    }
  };

  const handleHumanPass = async () => {
    if (isAtariUThinking || gameOver) return;

    try {
      if (window.pywebview) {
        const response = await window.pywebview.api.reqMove(-1, -1, 1, playerColor);

        if (response[0] === -1 && response[1] === -1) {
          const newCount = consecutivePasses + 1;
          setConsecutivePasses(newCount);
          triggerPassNotification("You");
          fetchScore();

          // --- KILL SWITCH ---
          if (newCount >= 2) {
            setGameOver("Game Over (Double Pass)");
            return;
          }

          if (useTimer) setUserTime(prev => prev + incrementTime);
          setTimeout(() => triggerAtariUTurn(), 50);
        }
      }
    } catch (err) {
      console.error("PyWebView Error during Human Pass:", err);
    }
  };

  const formatTime = (seconds) => {
    const m = Math.floor(seconds / 60);
    const s = seconds % 60;
    return `${m}:${s < 10 ? '0' : ''}${s}`;
  };

  const userColorClass = playerColor === 1 ? 'bg-slate-900' : 'bg-slate-100';
  const atariUColorClass = playerColor === 1 ? 'bg-slate-100' : 'bg-slate-900';

  const getScoreDisplay = () => {
    const adjS = netScore + (netCaptures * 2);
    if (adjS === 0) return "Game Even";
    return adjS > 0 ? `Black +${adjS}` : `White +${Math.abs(adjS)}`;
  };

  if (currentView === 'intro') {
    return <IntroCinematic onComplete={() => setCurrentView('menu')} />;
  }

  if (currentView === 'menu') {
    return (
      <div
        className="min-h-screen flex flex-col items-center justify-center p-8 text-slate-800 bg-[#EBE5D9] bg-cover bg-center bg-no-repeat"
        style={{
          backgroundImage: 'url(/suwa_board.webp)',
          backgroundBlendMode: 'multiply'
        }}
      >
        <div className="max-w-md w-full bg-[#EBE5D9]/85 backdrop-blur-sm rounded-2xl shadow-2xl border border-stone-400 p-10">
          <h1 className="text-3xl font-bold mb-8 text-center text-stone-800">AtariU Match Setup</h1>
          <div className="flex flex-col gap-6 mb-8">
            <div className="flex flex-col">
              <label className="font-semibold mb-2">Board Size</label>
              <select value={boardSize} onChange={(e) => setBoardSize(Number(e.target.value))} className="p-3 border rounded-lg outline-none">
                <option value={9}>9 x 9</option>
                <option value={13}>13 x 13</option>
                <option value={19}>19 x 19</option>
              </select>
            </div>
            <div className="flex flex-col">
              <label className="font-semibold mb-2">Komi</label>
              <select value={komiValue} onChange={(e) => setKomiValue(Number(e.target.value))} className="p-3 border rounded-lg outline-none">
                <option value={6.5}>6.5</option>
                <option value={7.5}>7.5</option>
              </select>
            </div>
            <div className="flex flex-col">
              <label className="font-semibold mb-2">Your Color</label>
              <div className="flex gap-4">
                <button onClick={() => setPlayerColor(1)} className={`flex-1 p-3 rounded-lg border font-bold ${playerColor === 1 ? 'bg-slate-900 text-white' : 'bg-white text-slate-600'}`}>Black</button>
                <button onClick={() => setPlayerColor(2)} className={`flex-1 p-3 rounded-lg border font-bold ${playerColor === 2 ? 'bg-slate-200 text-slate-900' : 'bg-white text-slate-600'}`}>White</button>
              </div>
            </div>
            <div className="flex flex-col gap-3 mt-2">
              <div className="flex items-center gap-3">
                <input type="checkbox" id="timer" checked={useTimer} onChange={(e) => setUseTimer(e.target.checked)} className="w-5 h-5 accent-stone-700" />
                <label htmlFor="timer" className="font-semibold text-stone-700">Timer ({mainTime || 0}s + {incrementTime || 0}s)</label>
              </div>
              {useTimer && (
                <div className="grid grid-cols-2 gap-4">
                  <div className="flex flex-col flex-1">
                    <label className="text-sm font-semibold mb-1 text-stone-700">Main (sec)</label>
                    <input
                      type="number"
                      min="1"
                      step="10"
                      value={mainTime}
                      onChange={(e) => setMainTime(e.target.value === '' ? '' : Math.max(0, Number(e.target.value)))}
                      className="w-full p-2 border rounded-lg outline-none"
                    />
                  </div>
                  <div className="flex flex-col flex-1">
                    <label className="text-sm font-semibold mb-1 text-stone-700">Increment (sec)</label>
                    <input
                      type="number"
                      min="0"
                      step="1"
                      value={incrementTime}
                      onChange={(e) => setIncrementTime(e.target.value === '' ? '' : Math.max(0, Number(e.target.value)))}
                      className="w-full p-2 border rounded-lg outline-none"
                    />
                  </div>
                </div>
              )}
            </div>
          </div>
          <button onClick={initializeGame} className="w-full py-4 bg-stone-800 hover:bg-stone-700 transition-colors text-white font-bold text-lg rounded-xl shadow-md">Start Match</button>
        </div>
      </div>
    );
  }


  // CurrentView = Play
  return (
    <div
      className="min-h-screen flex items-center justify-center p-8 bg-[#af9a73] bg-cover bg-center bg-no-repeat overflow-hidden"
      style={{
        backgroundImage: 'url(/washi_board.webp)',
        backgroundBlendMode: 'multiply'
      }}
    >
      <audio id="stone-sound" src="/stone.mp3" preload="auto"></audio>
      <audio id="pass-sound" src="/pass.mp3" preload="auto"></audio>

      {passData.visible && (
        <div className="absolute z-50 flex flex-col items-center justify-center animate-bounce">
          <div className="bg-stone-100 border border-stone-400 text-stone-900 font-extrabold text-3xl px-8 py-3 rounded-lg shadow-2xl tracking-wider uppercase">
            {passData.player} Passed!
          </div>
        </div>
      )}

      <div className="flex flex-row items-center justify-center gap-12 w-full max-w-7xl">
        <div className="flex flex-col gap-8 w-64 shrink-0">

          <div className="flex flex-col gap-2">
            <div className="flex items-center gap-3">
              <div className={`w-8 h-8 rounded-full border border-stone-500 shadow-sm ${atariUColorClass}`} />
              <div className="flex items-center gap-2">
                <img src="/atriU_logo_black.png" alt="AtariU" className="h-8 object-contain drop-shadow-sm" />
                {isAtariUThinking && !gameOver && <span className="w-2 h-2 rounded-full bg-white animate-pulse" />}
              </div>
            </div>
            {useTimer && (
              <span className={`font-mono text-3xl font-bold ml-11 ${atariUTime < 20 ? 'text-red-400' : 'text-stone-300'}`}>
                {formatTime(atariUTime)}
              </span>
            )}
          </div>

          <div className="w-full h-px bg-stone-500/30" />

          <div className="flex flex-col gap-2">
            <div className="flex items-center gap-3">
              <div className={`w-8 h-8 rounded-full border border-stone-500 shadow-sm ${userColorClass}`} />
              <span className="font-semibold text-2xl flex items-center gap-2 text-stone-900">
                You {!isAtariUThinking && !gameOver && <span className="w-2 h-2 rounded-full bg-white animate-pulse" />}
              </span>
            </div>
            {useTimer && (
              <span className={`font-mono text-3xl font-bold ml-11 ${userTime < 20 ? 'text-red-400' : 'text-stone-300'}`}>
                {formatTime(userTime)}
              </span>
            )}
          </div>

          <div className="flex flex-col gap-1 mt-2">
            {gameOver ? (
              <p className="text-xl font-bold text-red-700">
                {gameOver} <br />
                <span className="text-sm font-normal text-stone-200">(Net: {getScoreDisplay()})</span>
              </p>
            ) : (
              <p className="text-white font-mono">
                Advantage: <br />
                <span className="text-stone-200 text-xl font-bold">{getScoreDisplay()}</span>
              </p>
            )}
          </div>

          <div className="flex flex-col gap-3 mt-4">
            {!gameOver && (
              <button onClick={handleHumanPass} disabled={isAtariUThinking} className="w-full px-5 py-3 bg-stone-800 hover:bg-stone-700 disabled:opacity-50 border border-stone-700 text-stone-300 rounded shadow-sm transition-colors text-sm font-semibold">
                Pass Move
              </button>
            )}
            {!gameOver && (
              <button onClick={async () => { await fetchScore(); setGameOver("You Resigned."); }} className="w-full px-5 py-3 bg-stone-800 hover:bg-red-900 border border-stone-700 hover:border-red-800 text-stone-300 rounded shadow-sm transition-colors text-sm font-semibold">
                Resign
              </button>
            )}
            <button onClick={() => setCurrentView('menu')} className="w-full px-5 py-3 bg-stone-800 hover:bg-stone-700 border border-stone-700 text-stone-300 rounded shadow-sm transition-colors text-sm font-semibold">
              Menu
            </button>
          </div>
        </div>

        <div className="flex flex-col items-center shrink-0">
          <div className="flex flex-col items-center font-bold text-stone-500 text-sm">
            <div className="flex ml-6 mb-1">
              {Array.from({ length: boardSize }).map((_, i) => (
                <div key={i} className="w-9 text-center">{String.fromCharCode(65 + (i >= 8 ? i + 1 : i))}</div>
              ))}
            </div>

            <div className="flex">
              <div className="flex flex-col mr-2">
                {Array.from({ length: boardSize }).map((_, i) => (
                  <div key={i} className="h-9 flex items-center justify-end w-4">{boardSize - i}</div>
                ))}
              </div>

              <div className="bg-[#DCB35C] p-4 shadow-2xl rounded-sm border-2 border-[#b38f42]" style={{ display: 'grid', gridTemplateColumns: `repeat(${boardSize}, 2.25rem)`, gridTemplateRows: `repeat(${boardSize}, 2.25rem)` }}>
                {boardState.map((val, idx) => {
                  const r = Math.floor(idx / boardSize);
                  const c = idx % boardSize;
                  const isLast = idx === lastMoveIndex;

                  return (
                    <div key={idx} onClick={() => handlePlayerMove(idx)} className="relative flex items-center justify-center cursor-pointer">
                      <div className={`absolute h-[1px] bg-[#4a3b1e] ${c === 0 ? 'right-0 w-1/2' : c === boardSize - 1 ? 'left-0 w-1/2' : 'w-full'}`} />
                      <div className={`absolute w-[1px] bg-[#4a3b1e] ${r === 0 ? 'bottom-0 h-1/2' : r === boardSize - 1 ? 'top-0 h-1/2' : 'h-full'}`} />

                      {checkStarPoint(r, c, boardSize) && (
                        <div className="absolute w-1.5 h-1.5 bg-black rounded-full z-0" />
                      )}

                      {val && (
                        <div className={`absolute z-10 w-[26px] h-[26px] rounded-full shadow-md flex items-center justify-center ${val === 'b' ? 'bg-slate-900' : 'bg-slate-100'}`}>
                          {isLast && <div className={`w-2.5 h-2.5 rounded-full ${val === 'b' ? 'border-2 border-slate-400' : 'border-2 border-slate-500'}`} />}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      </div>

      <button
        onClick={() => setIsHeatmapOpen(!isHeatmapOpen)}
        className="text-white absolute right-0 top-1/2 -translate-y-1/2 z-40 bg-stone-800 hover:bg-stone-700 border-l border-t border-b border-stone-600 px-2 py-6 rounded-l text-[10px] font-bold tracking-widest uppercase [writing-mode:vertical-rl] transition-colors"
      >
        {isHeatmapOpen ? "Close Policy" : "AtariU Policy"}
      </button>

      <div
        className={`absolute top-0 right-0 h-full bg-[#1c1917] border-l border-stone-700 p-6 shadow-2xl transform transition-transform duration-300 ease-in-out z-30 flex flex-col justify-center ${isHeatmapOpen ? "translate-x-0" : "translate-x-full"}`}
        style={{ width: '400px' }}
      >
        <div className="flex flex-col h-full mt-10">
          <div className="flex items-center justify-between border-b border-stone-700 pb-3 mb-4">
            <h2 className="text-sm font-bold uppercase tracking-wider text-stone-300">NN Policy Priorities</h2>
          </div>

          <div className="bg-stone-800 p-3 rounded border border-stone-700 flex justify-between items-center mb-6">
            <span className="text-xs font-semibold text-stone-400">Pass Move Probability</span>
            <span className="text-sm font-mono font-bold text-amber-400 bg-stone-900 px-2 py-1 rounded border border-stone-700">
              {puctScores[boardSize * boardSize] !== undefined
                ? `${(puctScores[boardSize * boardSize] * 100).toFixed(2)}%`
                : "0.00%"}
            </span>
          </div>

          <div
            className="bg-[#DCB35C] border-2 border-[#b38f42] grid p-1 rounded self-center"
            style={{
              gridTemplateColumns: `repeat(${boardSize}, minmax(0, 1fr))`,
              gridTemplateRows: `repeat(${boardSize}, minmax(0, 1fr))`,
              width: "332px",
              height: "332px"
            }}
          >
            {Array.from({ length: boardSize * boardSize }).map((_, idx) => {
              const val = puctScores[idx] || 0;
              const pct = (val * 100).toFixed(1);
              const r = Math.floor(idx / boardSize);
              const c = idx % boardSize;

              return (
                <div
                  key={idx}
                  className="relative flex items-center justify-center"
                  style={{ backgroundColor: `rgba(220, 38, 38, ${Math.min(val * 2.5, 0.85)})` }}
                >
                  <div className={`absolute h-[1px] bg-black/30 ${c === 0 ? 'right-0 w-1/2' : c === boardSize - 1 ? 'left-0 w-1/2' : 'w-full'}`} />
                  <div className={`absolute w-[1px] bg-black/30 ${r === 0 ? 'bottom-0 h-1/2' : r === boardSize - 1 ? 'top-0 h-1/2' : 'h-full'}`} />

                  {checkStarPoint(r, c, boardSize) && (
                    <div className="absolute w-1.5 h-1.5 bg-black rounded-full z-0" />
                  )}

                  {val > 0.005 && (
                    <span className="relative z-10 text-[8px] sm:text-[10px] font-mono font-bold text-black drop-shadow-md bg-[#deb887]/40 px-[2px] rounded">
                      {pct}
                    </span>
                  )}
                </div>
              );
            })}
          </div>

          <div className="mt-8 text-[11px] text-stone-500 text-center leading-relaxed">
            Displays PUCT evaluation criteria combined with Neural Network priors across active branches.
          </div>
        </div>
      </div>
    </div>
  );
}
