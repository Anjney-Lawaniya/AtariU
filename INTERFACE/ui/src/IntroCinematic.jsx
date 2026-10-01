import React, { useState } from 'react';

export default function IntroCinematic({ onComplete }) {
    const [img, setImg] = useState(false);
    const [ext, setExt] = useState(false);

    const handleTime = (e) => {
        if (e.currentTarget.currentTime >= 7.0 && !img) {
            setImg(true);
        }
    };

    const handleEnd = () => {
        setImg(true);
        setTimeout(() => {
            setExt(true);
            setTimeout(() => {
                if (onComplete) onComplete();
            }, 800);
        }, 1200);
    };

    return (
        <div className="fixed inset-0 w-screen h-screen bg-black overflow-hidden z-50 select-none">
            <video
                src="/atariU_intro.mp4"
                autoPlay
                muted
                playsInline
                onTimeUpdate={handleTime}
                onEnded={handleEnd}
                className="w-full h-full object-cover pointer-events-none"
                style={{
                    filter: 'contrast(1.8) brightness(1.05)',
                    transform: 'scale(1.04)'
                }}
            />

            <div
                className="absolute inset-0 flex items-center justify-center bg-black pointer-events-none transition-opacity duration-300"
                style={{ opacity: img ? 1 : 0 }}
            >
                <img
                    src="/atariU_logo_white.png"
                    alt="AtariU"
                    className="w-auto h-40 max-w-[70vw] object-contain drop-shadow-[0_0_20px_rgba(255,255,255,0.15)]"
                />
            </div>

            <div
                className="absolute inset-0 bg-black pointer-events-none transition-opacity duration-700"
                style={{ opacity: ext ? 1 : 0 }}
            />
        </div>
    );
}