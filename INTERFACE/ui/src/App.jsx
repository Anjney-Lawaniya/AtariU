import { useState, useEffect } from 'react';

export default function App() {
  const [currentView, setCurrentView] = useState('menu');
  const [boardSize, setBoardSize] = useState(9);
  const [komiValue, setKomiValue] = useState(6.5);
  const [playerColor, setPlayerColor] = useState(1); 
  const [useTimer, setUseTimer] = useState(false);
  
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
      audioEl.play().catch(() => {});
    }
  };

  const triggerPassNotification = (playerName) => {
    setPassData({ visible: true, player: playerName });
    const audioEl = document.getElementById('pass-sound');
    if (audioEl) {
      audioEl.currentTime = 0;
      audioEl.play().catch(() => {});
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
    if (window.pywebview) {
      await window.pywebview.api.initGame(boardSize, komiValue);
    }
    setBoardState(Array(boardSize * boardSize).fill(null));
    setUserTime(90);
    setAtariUTime(90);
    setGameOver(false);
    setLastMoveIndex(-1);
    setNetScore(0);
    setPuctScores([]);
    setCurrentView('game');
    setConsecutivePasses(0);
    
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
        const atariUColor = playerColor === 1 ? 2 : 1;
        const response = await window.pywebview.api.reqMove(-1, -1, 0, atariUColor);
        
        // Populate heatmap
        if (response[3] && response[3].length > 0) {
          setPuctScores(response[3]);
        }

        // Handle AI Pass
        if (response[0] === -1 && response[1] === -1) {
          triggerPassNotification("AtariU");
          fetchScore();
          if (useTimer) setAtariUTime(prev => prev + 3);
          
          // --- KILL SWITCH ---
          setConsecutivePasses(prev => {
            const nextCount = prev + 1;
            if (nextCount >= 2) setGameOver("Game Over (Double Pass)");
            return nextCount;
          });
        } 
        // Handle Normal AI Move
        else if (response[0] !== -2) {
          const index = (response[0] * boardSize) + response[1];
          const newMasterBoard = response[2].map(val => val === 1 ? 'b' : (val === 2 ? 'w' : null));
          
          setConsecutivePasses(0);
          setBoardState(newMasterBoard);
          setLastMoveIndex(index);
          playStoneSound();
          fetchScore();
          if (useTimer) setAtariUTime(prev => prev + 3); 
        }
      }
    } catch (err) {
      console.error("PyWebView Error during AI Turn:", err);
    } finally {
      setIsAtariUThinking(false);
    }
  };

  const handlePlayerMove = async (index) => {
    if (boardState[index] || isAtariUThinking || gameOver) return;
    
    const row = Math.floor(index / boardSize);
    const col = index % boardSize;
    
    try {
      if (window.pywebview) {
        const response = await window.pywebview.api.reqMove(row, col, 1, playerColor);
        
        if (response[0] !== -2) {
          const newMasterBoard = response[2].map(val => val === 1 ? 'b' : (val === 2 ? 'w' : null));
          setConsecutivePasses(0);
          setBoardState(newMasterBoard);
          setLastMoveIndex(index);
          playStoneSound();
          fetchScore();
          if (useTimer) setUserTime(prev => prev + 3); 
          
          setTimeout(() => triggerAtariUTurn(), 50);
        }
      }
    } catch (err) {
      console.error("PyWebView Error during Human Turn:", err);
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
          
          if (useTimer) setUserTime(prev => prev + 3);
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
    if (netScore === 0) return "Game Even";
    return netScore > 0 ? `Black +${netScore}` : `White +${Math.abs(netScore)}`;
  };

  if (currentView === 'menu') {
    return (
      <div className="min-h-screen bg-stone-900 flex flex-col items-center justify-center p-8 text-slate-800">
        <div className="max-w-md w-full bg-stone-100 rounded-2xl shadow-xl border border-stone-300 p-10">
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
              <input type="number" step="0.5" value={komiValue} onChange={(e) => setKomiValue(Number(e.target.value))} className="p-3 border rounded-lg outline-none" />
            </div>
            <div className="flex flex-col">
              <label className="font-semibold mb-2">Your Color</label>
              <div className="flex gap-4">
                <button onClick={() => setPlayerColor(1)} className={`flex-1 p-3 rounded-lg border font-bold ${playerColor === 1 ? 'bg-slate-900 text-white' : 'bg-white text-slate-600'}`}>Black</button>
                <button onClick={() => setPlayerColor(2)} className={`flex-1 p-3 rounded-lg border font-bold ${playerColor === 2 ? 'bg-slate-200 text-slate-900' : 'bg-white text-slate-600'}`}>White</button>
              </div>
            </div>
            <div className="flex items-center gap-3 mt-2">
              <input type="checkbox" id="timer" checked={useTimer} onChange={(e) => setUseTimer(e.target.checked)} className="w-5 h-5 accent-stone-700" />
              <label htmlFor="timer" className="font-semibold text-stone-700">Timer (90s + 3s)</label>
            </div>
          </div>
          <button onClick={initializeGame} className="w-full py-4 bg-stone-800 hover:bg-stone-700 transition-colors text-white font-bold text-lg rounded-xl shadow-md">Start Match</button>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen relative overflow-hidden bg-stone-900 flex flex-col items-center justify-center py-8 px-4 text-stone-200 font-sans select-none">
      <audio id="stone-sound" src="/stone.wav" preload="auto"></audio>
      <audio id="pass-sound" src="/pass.mp3" preload="auto"></audio>

      {/* Pass Animation Overlay */}
      {passData.visible && (
        <div className="absolute z-50 flex flex-col items-center justify-center animate-bounce">
          <div className="bg-stone-100 border border-stone-400 text-stone-900 font-extrabold text-3xl px-8 py-3 rounded-lg shadow-2xl tracking-wider uppercase">
            {passData.player} Passed!
          </div>
        </div>
      )}

      {/* AtariU Status */}
      <div className="w-full max-w-[fit-content] flex items-center justify-between gap-12 mb-4 px-2">
        <div className="flex items-center gap-3">
          <div className={`w-5 h-5 rounded-full border border-stone-500 shadow-sm ${atariUColorClass}`} />
          <span className="font-semibold text-lg flex items-center gap-2">
            AtariU {isAtariUThinking && !gameOver && <span className="w-2 h-2 rounded-full bg-stone-400 animate-pulse" />}
          </span>
        </div>
        {useTimer && (
          <span className={`font-mono text-xl font-bold ${atariUTime < 20 ? 'text-red-400' : 'text-stone-300'}`}>
            {formatTime(atariUTime)}
          </span>
        )}
      </div>

      {/* The Board Area */}
      <div className="flex flex-col items-center">
        <div className="flex flex-col items-center font-bold text-stone-500 text-sm">
          {/* Column Coordinates */}
          <div className="flex ml-6 mb-1">
            {Array.from({ length: boardSize }).map((_, i) => (
              <div key={i} className="w-9 text-center">{String.fromCharCode(65 + (i >= 8 ? i + 1 : i))}</div>
            ))}
          </div>

          <div className="flex">
            {/* Row Coordinates */}
            <div className="flex flex-col mr-2">
              {Array.from({ length: boardSize }).map((_, i) => (
                <div key={i} className="h-9 flex items-center justify-end w-4">{boardSize - i}</div>
              ))}
            </div>

            {/* The Board */}
            <div className="bg-[#DCB35C] p-4 shadow-2xl rounded-sm border-2 border-[#b38f42]" style={{ display: 'grid', gridTemplateColumns: `repeat(${boardSize}, 2.25rem)`, gridTemplateRows: `repeat(${boardSize}, 2.25rem)` }}>
              {boardState.map((cellValue, index) => {
                const currentRow = Math.floor(index / boardSize);
                const currentCol = index % boardSize;
                const isLastMove = index === lastMoveIndex;
                
                return (
                  <div key={index} onClick={() => handlePlayerMove(index)} className="relative flex items-center justify-center cursor-pointer">
                    <div className={`absolute h-[1px] bg-[#4a3b1e] ${currentCol === 0 ? 'right-0 w-1/2' : currentCol === boardSize - 1 ? 'left-0 w-1/2' : 'w-full'}`} />
                    <div className={`absolute w-[1px] bg-[#4a3b1e] ${currentRow === 0 ? 'bottom-0 h-1/2' : currentRow === boardSize - 1 ? 'top-0 h-1/2' : 'h-full'}`} />
                    
                    {checkStarPoint(currentRow, currentCol, boardSize) && (
                      <div className="absolute w-1.5 h-1.5 bg-black rounded-full z-0" />
                    )}
                    
                    {cellValue && (
                      <div className={`absolute z-10 w-[26px] h-[26px] rounded-full shadow-md flex items-center justify-center ${cellValue === 'b' ? 'bg-slate-900' : 'bg-slate-100'}`}>
                        {isLastMove && <div className={`w-2.5 h-2.5 rounded-full ${cellValue === 'b' ? 'border-2 border-slate-400' : 'border-2 border-slate-500'}`} />}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>

      {/* User Status & Controls */}
      <div className="w-full max-w-[fit-content] flex items-center justify-between gap-12 mt-4 px-2">
        <div className="flex items-center gap-3">
          <div className={`w-5 h-5 rounded-full border border-stone-500 shadow-sm ${userColorClass}`} />
          <span className="font-semibold text-lg flex items-center gap-2">
            You {!isAtariUThinking && !gameOver && <span className="w-2 h-2 rounded-full bg-stone-400 animate-pulse" />}
          </span>
        </div>
        {useTimer && (
          <span className={`font-mono text-xl font-bold ${userTime < 20 ? 'text-red-400' : 'text-stone-300'}`}>
            {formatTime(userTime)}
          </span>
        )}
      </div>

      {/* Score & Buttons */}
      <div className="mt-8 flex flex-col items-center gap-4">
        {gameOver ? (
          <p className="text-xl font-bold text-red-400">{gameOver} (Net Score: {getScoreDisplay()})</p>
        ) : (
          <p className="text-stone-400 font-mono">Advantage: <span className="text-stone-200">{getScoreDisplay()}</span></p>
        )}
        
        <div className="flex gap-4">
          {!gameOver && (
            <button onClick={handleHumanPass} disabled={isAtariUThinking} className="px-5 py-2 bg-stone-800 hover:bg-stone-700 disabled:opacity-50 border border-stone-700 text-stone-300 rounded transition-colors text-sm">
              Pass Move
            </button>
          )}
          {!gameOver && (
            <button onClick={async () => { await fetchScore(); setGameOver("You Resigned."); }} className="px-5 py-2 bg-stone-800 hover:bg-red-900/60 border border-stone-700 hover:border-red-800 text-stone-300 rounded transition-colors text-sm">
              Resign
            </button>
          )}
          <button onClick={() => setCurrentView('menu')} className="px-5 py-2 bg-stone-800 hover:bg-stone-700 border border-stone-700 text-stone-300 rounded transition-colors text-sm">
            Menu
          </button>
        </div>
      </div>

      {/* ========================================== */}
      {/* HEATMAP DRAWER (RIGHT PANEL)               */}
      {/* ========================================== */}
      
      <button
        onClick={() => setIsHeatmapOpen(!isHeatmapOpen)}
        className="absolute right-0 top-1/2 -translate-y-1/2 z-40 bg-stone-800 hover:bg-stone-700 border-l border-t border-b border-stone-600 px-2 py-6 rounded-l text-[10px] font-bold tracking-widest uppercase [writing-mode:vertical-rl] transition-colors"
      >
        {isHeatmapOpen ? "Close Policy" : "AtariU Policy"}
      </button>

      <div
        className={`absolute top-0 right-0 h-full bg-[#1c1917] border-l border-stone-700 p-6 shadow-2xl transform transition-transform duration-300 ease-in-out z-30 flex flex-col justify-center ${
          isHeatmapOpen ? "translate-x-0" : "translate-x-full"
        }`}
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
            {Array.from({ length: boardSize * boardSize }).map((_, index) => {
              const scoreValue = puctScores[index] || 0;
              const displayPercentage = (scoreValue * 100).toFixed(1);
              
              // Add row and col calculation for the lines
              const currentRow = Math.floor(index / boardSize);
              const currentCol = index % boardSize;

              return (
                <div
                  key={index}
                  className="relative flex items-center justify-center"
                  style={{ backgroundColor: `rgba(220, 38, 38, ${Math.min(scoreValue * 2.5, 0.85)})` }}
                >
                  {/* Draw the center crosses matching the main board */}
                  <div className={`absolute h-[1px] bg-black/30 ${currentCol === 0 ? 'right-0 w-1/2' : currentCol === boardSize - 1 ? 'left-0 w-1/2' : 'w-full'}`} />
                  <div className={`absolute w-[1px] bg-black/30 ${currentRow === 0 ? 'bottom-0 h-1/2' : currentRow === boardSize - 1 ? 'top-0 h-1/2' : 'h-full'}`} />
                  
                  {/* Star Points (Hoshi) */}
                  {checkStarPoint(currentRow, currentCol, boardSize) && (
                    <div className="absolute w-1.5 h-1.5 bg-black rounded-full z-0" />
                  )}

                  {scoreValue > 0.005 && (
                    <span className="relative z-10 text-[8px] sm:text-[10px] font-mono font-bold text-black drop-shadow-md bg-[#deb887]/40 px-[2px] rounded">
                      {displayPercentage}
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