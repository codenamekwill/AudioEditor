#!/usr/bin/env python3
from __future__ import annotations

import os, sys, json, math, traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from scipy import signal

from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

try:
    import sounddevice as sd
except Exception:
    sd = None

AUDIO_FILTER = "Audio files (*.wav *.flac *.aiff *.aif *.ogg *.mp3 *.m4a);;All files (*)"


def mono(y: np.ndarray) -> np.ndarray:
    return y.mean(axis=1) if y.ndim == 2 else y


def peak_db(y):
    p = float(np.max(np.abs(y))) if y.size else 0.0
    return -120.0 if p <= 0 else 20 * math.log10(p)


def rms_db(y):
    r = float(np.sqrt(np.mean(np.square(y)))) if y.size else 0.0
    return -120.0 if r <= 0 else 20 * math.log10(r)


def human_time(sec: float) -> str:
    return f"{sec/60:.1f} min" if sec >= 60 else f"{sec:.2f} s"


def resample_to(y: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    if sr_from == sr_to:
        return y
    g = math.gcd(sr_from, sr_to)
    return signal.resample_poly(y, sr_to // g, sr_from // g, axis=0)


@dataclass
class AudioFile:
    path: str
    y: np.ndarray
    sr: int
    processed: Optional[np.ndarray] = None

    @property
    def name(self): return Path(self.path).name
    @property
    def channels(self): return 1 if self.y.ndim == 1 else self.y.shape[1]
    @property
    def duration(self): return len(self.y) / self.sr


class DropList(QtWidgets.QListWidget):
    filesDropped = QtCore.Signal(list)
    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls(): e.acceptProposedAction()
    def dragMoveEvent(self, e): e.acceptProposedAction()
    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        self.filesDropped.emit(paths); e.acceptProposedAction()


class AudioToolkit(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Audio Forensics Toolkit")
        self.resize(1420, 900)
        self.files: list[AudioFile] = []
        self.current: Optional[AudioFile] = None
        self.stream = None
        self.play_data = None
        self.play_pos = 0
        self.build_ui()
        self.statusBar().showMessage("Drop audio files into the left panel or click Add Files.")

    def build_ui(self):
        central = QtWidgets.QWidget(); self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)
        splitter = QtWidgets.QSplitter(); root.addWidget(splitter)

        left = QtWidgets.QWidget(); ll = QtWidgets.QVBoxLayout(left)
        add = QtWidgets.QPushButton("Add Files"); add.clicked.connect(self.add_files)
        self.file_list = DropList(); self.file_list.filesDropped.connect(self.load_paths)
        self.file_list.currentRowChanged.connect(self.select_file)
        rem = QtWidgets.QPushButton("Remove Selected"); rem.clicked.connect(self.remove_file)
        ll.addWidget(add); ll.addWidget(self.file_list, 1); ll.addWidget(rem)
        splitter.addWidget(left)

        right = QtWidgets.QWidget(); rl = QtWidgets.QVBoxLayout(right)
        self.tabs = QtWidgets.QTabWidget(); rl.addWidget(self.tabs, 1)
        self.build_analyze_tab(); self.build_compare_tab(); self.build_repair_tab()
        splitter.addWidget(right); splitter.setSizes([260, 1160])

    def build_analyze_tab(self):
        tab=QtWidgets.QWidget(); layout=QtWidgets.QVBoxLayout(tab)
        bar=QtWidgets.QHBoxLayout()
        self.btn_analyze=QtWidgets.QPushButton("Analyze Selected"); self.btn_analyze.clicked.connect(self.analyze_current)
        self.btn_play=QtWidgets.QPushButton("Play Original"); self.btn_play.clicked.connect(lambda:self.play(False))
        self.btn_stop=QtWidgets.QPushButton("Stop"); self.btn_stop.clicked.connect(self.stop)
        bar.addWidget(self.btn_analyze); bar.addWidget(self.btn_play); bar.addWidget(self.btn_stop); bar.addStretch()
        layout.addLayout(bar)
        split=QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.wave=pg.PlotWidget(title="Waveform"); self.wave.setLabel('bottom','Time','s'); self.wave.showGrid(x=True,y=True,alpha=.2)
        self.spec=pg.PlotWidget(title="Spectrogram"); self.spec.setLabel('bottom','Time','s'); self.spec.setLabel('left','Frequency','Hz')
        self.spec_img=pg.ImageItem(); self.spec.addItem(self.spec_img)
        self.spectrum=pg.PlotWidget(title="Average Spectrum"); self.spectrum.setLabel('bottom','Frequency','Hz'); self.spectrum.setLabel('left','Magnitude','dB'); self.spectrum.setLogMode(x=True,y=False); self.spectrum.showGrid(x=True,y=True,alpha=.2)
        split.addWidget(self.wave); split.addWidget(self.spec); split.addWidget(self.spectrum); split.setSizes([250,350,250])
        layout.addWidget(split, 1)
        self.analysis_text=QtWidgets.QPlainTextEdit(); self.analysis_text.setReadOnly(True); self.analysis_text.setMaximumHeight(190)
        layout.addWidget(self.analysis_text)
        self.tabs.addTab(tab,"Analyze")

    def build_compare_tab(self):
        tab=QtWidgets.QWidget(); layout=QtWidgets.QVBoxLayout(tab)
        top=QtWidgets.QHBoxLayout(); self.combo_a=QtWidgets.QComboBox(); self.combo_b=QtWidgets.QComboBox()
        btn=QtWidgets.QPushButton("Compare A vs B"); btn.clicked.connect(self.compare)
        top.addWidget(QtWidgets.QLabel("A:")); top.addWidget(self.combo_a,1); top.addWidget(QtWidgets.QLabel("B:")); top.addWidget(self.combo_b,1); top.addWidget(btn)
        layout.addLayout(top)
        self.diff_plot=pg.PlotWidget(title="Aligned Difference / Null Signal"); self.diff_plot.setLabel('bottom','Time','s'); self.diff_plot.showGrid(x=True,y=True,alpha=.2)
        layout.addWidget(self.diff_plot,1)
        self.compare_text=QtWidgets.QPlainTextEdit(); self.compare_text.setReadOnly(True); self.compare_text.setMaximumHeight(300); layout.addWidget(self.compare_text)
        self.tabs.addTab(tab,"Compare")

    def build_repair_tab(self):
        tab=QtWidgets.QWidget(); layout=QtWidgets.QVBoxLayout(tab)
        form=QtWidgets.QGridLayout(); r=0
        self.cb_dc=QtWidgets.QCheckBox("Remove DC offset"); self.cb_dc.setChecked(True)
        self.cb_click=QtWidgets.QCheckBox("Reduce clicks / impulse spikes")
        self.cb_hum=QtWidgets.QCheckBox("Remove electrical hum")
        self.hum_freq=QtWidgets.QComboBox(); self.hum_freq.addItems(["60","50"])
        self.cb_hp=QtWidgets.QCheckBox("High-pass rumble filter"); self.hp_freq=QtWidgets.QSpinBox(); self.hp_freq.setRange(10,200); self.hp_freq.setValue(25); self.hp_freq.setSuffix(" Hz")
        self.cb_noise=QtWidgets.QCheckBox("Conservative spectral noise reduction")
        self.noise_strength=QtWidgets.QDoubleSpinBox(); self.noise_strength.setRange(0.1,2.0); self.noise_strength.setSingleStep(.1); self.noise_strength.setValue(.7)
        self.cb_norm=QtWidgets.QCheckBox("Normalize peak"); self.cb_norm.setChecked(True); self.norm_db=QtWidgets.QDoubleSpinBox(); self.norm_db.setRange(-12,-.1); self.norm_db.setValue(-1.0); self.norm_db.setSuffix(" dBFS")
        self.cb_fade=QtWidgets.QCheckBox("5 ms edge fades"); self.cb_fade.setChecked(True)
        widgets=[(self.cb_dc,None),(self.cb_click,None),(self.cb_hum,self.hum_freq),(self.cb_hp,self.hp_freq),(self.cb_noise,self.noise_strength),(self.cb_norm,self.norm_db),(self.cb_fade,None)]
        for a,b in widgets:
            form.addWidget(a,r,0); 
            if b: form.addWidget(b,r,1)
            r+=1
        layout.addLayout(form)
        buttons=QtWidgets.QHBoxLayout()
        run=QtWidgets.QPushButton("Build Processed Preview"); run.clicked.connect(self.repair)
        po=QtWidgets.QPushButton("Play Original"); po.clicked.connect(lambda:self.play(False))
        pp=QtWidgets.QPushButton("Play Processed"); pp.clicked.connect(lambda:self.play(True))
        stop=QtWidgets.QPushButton("Stop"); stop.clicked.connect(self.stop)
        exp=QtWidgets.QPushButton("Export Processed"); exp.clicked.connect(self.export)
        for b in (run,po,pp,stop,exp): buttons.addWidget(b)
        buttons.addStretch(); layout.addLayout(buttons)
        self.repair_plot=pg.PlotWidget(title="Processed Preview"); self.repair_plot.setLabel('bottom','Time','s'); self.repair_plot.showGrid(x=True,y=True,alpha=.2); layout.addWidget(self.repair_plot,1)
        self.repair_text=QtWidgets.QPlainTextEdit(); self.repair_text.setReadOnly(True); self.repair_text.setMaximumHeight(200); layout.addWidget(self.repair_text)
        self.tabs.addTab(tab,"Repair")

    def add_files(self):
        paths,_=QtWidgets.QFileDialog.getOpenFileNames(self,"Choose audio files","",AUDIO_FILTER)
        self.load_paths(paths)

    def load_paths(self, paths):
        for path in paths:
            try:
                y,sr=sf.read(path,dtype='float32',always_2d=False)
                if y.ndim>2: raise ValueError("Unsupported channel layout")
                af=AudioFile(path,y,sr); self.files.append(af); self.file_list.addItem(af.name)
            except Exception as e:
                QtWidgets.QMessageBox.warning(self,"Could not open",f"{path}\n\n{e}")
        self.refresh_combos()
        if self.files and self.file_list.currentRow()<0: self.file_list.setCurrentRow(0)

    def refresh_combos(self):
        names=[f.name for f in self.files]
        a,b=self.combo_a.currentIndex(),self.combo_b.currentIndex()
        self.combo_a.clear(); self.combo_b.clear(); self.combo_a.addItems(names); self.combo_b.addItems(names)
        if len(names)>1: self.combo_b.setCurrentIndex(1)
        if 0<=a<len(names): self.combo_a.setCurrentIndex(a)
        if 0<=b<len(names): self.combo_b.setCurrentIndex(b)

    def remove_file(self):
        i=self.file_list.currentRow()
        if i>=0: self.files.pop(i); self.file_list.takeItem(i); self.refresh_combos()

    def select_file(self,i):
        self.current=self.files[i] if 0<=i<len(self.files) else None
        if self.current: self.draw_basic(self.current)

    def draw_basic(self,af):
        y=mono(af.y); n=min(len(y),200000); idx=np.linspace(0,len(y)-1,n).astype(int) if len(y)>n else np.arange(len(y)); t=idx/af.sr
        self.wave.clear(); self.wave.plot(t,y[idx],pen=pg.mkPen(width=1))
        self.statusBar().showMessage(f"{af.name} — {af.sr:,} Hz, {af.channels} ch, {human_time(af.duration)}")

    def analyze_current(self):
        af=self.current
        if not af: return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            y=mono(af.y).astype(np.float64); sr=af.sr
            nper=min(4096,max(256,2**int(math.floor(math.log2(max(256,len(y)//200))))))
            f,t,Z=signal.stft(y,sr,nperseg=nper,noverlap=int(nper*.75),boundary=None)
            mag=np.abs(Z)+1e-12; db=20*np.log10(mag); db=np.maximum(db,db.max()-90)
            self.spec_img.setImage(db.T,autoLevels=False,levels=(db.max()-90,db.max()))
            self.spec_img.setRect(QtCore.QRectF(0,float(f[0]),float(t[-1] if len(t) else af.duration),float(f[-1]-f[0] if len(f)>1 else sr/2)))
            self.spec.setYRange(0,min(sr/2,22000))
            avg=20*np.log10(np.mean(mag,axis=1)+1e-12); self.spectrum.clear(); self.spectrum.plot(f[1:],avg[1:],pen=pg.mkPen(width=1))
            # anomalies
            peak=np.max(np.abs(y)); clip_count=int(np.sum(np.abs(y)>=.999)); dc=float(np.mean(y)); rms=float(np.sqrt(np.mean(y*y)))
            dy=np.diff(y); med=np.median(np.abs(dy))+1e-12; click_idx=np.where(np.abs(dy)>max(.25,15*med))[0]
            frame=2048; hop=1024
            if len(y)>=frame:
                frames=np.lib.stride_tricks.sliding_window_view(y,frame)[::hop]; frms=np.sqrt(np.mean(frames*frames,axis=1)); dropout=int(np.sum(frms<max(1e-5,rms*.01)))
            else: dropout=0
            def band_power(center):
                k=np.argmin(np.abs(f-center)); return float(np.mean(mag[max(0,k-1):k+2]))
            floor=float(np.median(np.mean(mag,axis=1)))+1e-12
            hum60=20*np.log10((band_power(60)+1e-12)/floor); hum50=20*np.log10((band_power(50)+1e-12)/floor)
            centroid=float(np.sum(f*np.mean(mag,axis=1))/np.sum(np.mean(mag,axis=1)))
            crest=20*np.log10((peak+1e-12)/(rms+1e-12))
            lines=[f"FILE: {af.name}",f"Sample rate: {sr:,} Hz | Channels: {af.channels} | Duration: {human_time(af.duration)}",f"Peak: {peak_db(y):.2f} dBFS | RMS: {rms_db(y):.2f} dBFS | Crest factor: {crest:.2f} dB",f"DC offset: {dc:+.6f} | Spectral centroid: {centroid:.0f} Hz","", "AUTOMATIC FLAGS"]
            flags=[]
            if clip_count: flags.append(f"• {clip_count:,} samples at/near digital full scale; clipping or hard limiting may be present.")
            if abs(dc)>.002: flags.append(f"• DC offset is elevated ({dc:+.5f}).")
            if len(click_idx): flags.append(f"• {len(click_idx):,} abrupt sample transitions exceeded the click threshold; musical transients can trigger this.")
            if dropout: flags.append(f"• {dropout} very-low-energy frames may be dropouts or intentional silence.")
            if max(hum50,hum60)>18: flags.append(f"• Narrow mains-frequency energy is elevated: 50 Hz {hum50:.1f} dB / 60 Hz {hum60:.1f} dB above spectral median.")
            low=np.mean(mag[(f>=10)&(f<=30)]) if np.any((f>=10)&(f<=30)) else 0
            bass=np.mean(mag[(f>=40)&(f<=120)]) if np.any((f>=40)&(f<=120)) else 1e-12
            if low>bass*.7: flags.append("• Strong sub-30 Hz energy suggests rumble or DC-adjacent low-frequency content.")
            if not flags: flags=["• No high-confidence technical anomaly crossed the current thresholds."]
            lines.extend(flags); lines.extend(["","These are clues, not proof. Drums, distortion, synth tones, and intentional silence can resemble defects."])
            self.analysis_text.setPlainText("\n".join(lines))
        except Exception as e:
            QtWidgets.QMessageBox.critical(self,"Analysis error",f"{e}\n\n{traceback.format_exc()}")
        finally: QtWidgets.QApplication.restoreOverrideCursor()

    def compare(self):
        ia,ib=self.combo_a.currentIndex(),self.combo_b.currentIndex()
        if ia<0 or ib<0 or ia==ib: return
        a,b=self.files[ia],self.files[ib]
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            ya=mono(a.y).astype(np.float64); yb=mono(b.y).astype(np.float64); sr=max(a.sr,b.sr)
            ya=resample_to(ya,a.sr,sr); yb=resample_to(yb,b.sr,sr)
            # coarse alignment on max 60 sec, downsampled envelope
            maxn=min(len(ya),len(yb),sr*60); step=max(1,sr//2000)
            ea=np.abs(ya[:maxn:step]); eb=np.abs(yb[:maxn:step]); ea-=ea.mean(); eb-=eb.mean()
            corr=signal.correlate(ea,eb,mode='full',method='fft'); lag_small=int(np.argmax(corr)-(len(eb)-1)); lag=lag_small*step
            if lag>0: ya2=ya[lag:]; yb2=yb
            else: ya2=ya; yb2=yb[-lag:]
            n=min(len(ya2),len(yb2)); ya2=ya2[:n]; yb2=yb2[:n]
            gain=float(np.dot(ya2,yb2)/(np.dot(yb2,yb2)+1e-12)); ybg=yb2*gain; diff=ya2-ybg
            c=float(np.corrcoef(ya2,yb2)[0,1]) if n>2 else 0
            # spectrum distance
            f,pa=signal.welch(ya2,sr,nperseg=min(8192,n)); _,pb=signal.welch(yb2,sr,nperseg=min(8192,n))
            da=10*np.log10(pa+1e-15); db=10*np.log10(pb+1e-15); specdist=float(np.sqrt(np.mean((da-db)**2)))
            self.diff_plot.clear(); take=min(n,300000); idx=np.linspace(0,n-1,take).astype(int); self.diff_plot.plot(idx/sr,diff[idx],pen=pg.mkPen(width=1))
            lines=[f"A: {a.name}",f"B: {b.name}","",f"Estimated alignment offset (A relative to B): {lag/sr:+.6f} s",f"Waveform correlation after alignment: {c:.5f}",f"Best-fit gain applied to B for null test: {20*np.log10(abs(gain)+1e-12):+.2f} dB",f"Null/difference RMS: {rms_db(diff):.2f} dBFS",f"Average spectral distance: {specdist:.2f} dB RMS","",f"A — duration {a.duration:.3f}s | peak {peak_db(ya):.2f} dBFS | RMS {rms_db(ya):.2f} dBFS | {a.sr:,} Hz | {a.channels} ch",f"B — duration {b.duration:.3f}s | peak {peak_db(yb):.2f} dBFS | RMS {rms_db(yb):.2f} dBFS | {b.sr:,} Hz | {b.channels} ch","", "Interpretation:"]
            if c>.999 and rms_db(diff)<-50: lines.append("• The files are extremely similar after time and gain alignment.")
            elif c>.98: lines.append("• The files are strongly related, but processing, encoding, edits, or level changes remain.")
            else: lines.append("• The files differ substantially or could not be aligned confidently.")
            if abs(a.duration-b.duration)>.02: lines.append(f"• Duration differs by {abs(a.duration-b.duration):.3f} seconds.")
            if a.sr!=b.sr: lines.append("• Sample rates differ; comparison resampled both to a common rate.")
            self.compare_text.setPlainText("\n".join(lines))
        except Exception as e: QtWidgets.QMessageBox.critical(self,"Comparison error",f"{e}\n\n{traceback.format_exc()}")
        finally: QtWidgets.QApplication.restoreOverrideCursor()

    def repair(self):
        af=self.current
        if not af:return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            y=af.y.astype(np.float64).copy(); sr=af.sr; actions=[]
            if self.cb_dc.isChecked(): y-=np.mean(y,axis=0); actions.append("Removed per-channel DC offset")
            if self.cb_click.isChecked():
                Y=y[:,None] if y.ndim==1 else y
                for ch in range(Y.shape[1]):
                    x=Y[:,ch]; d=np.abs(np.diff(x)); th=max(.25,15*(np.median(d)+1e-12)); idx=np.where(d>th)[0]+1
                    idx=idx[(idx>2)&(idx<len(x)-3)]
                    for i in idx: x[i]=(x[i-2]+x[i-1]+x[i+1]+x[i+2])/4
                y=Y[:,0] if af.y.ndim==1 else Y; actions.append("Interpolated isolated high-amplitude sample discontinuities")
            if self.cb_hum.isChecked():
                base=int(self.hum_freq.currentText())
                for hz in range(base,min(sr//2-1,base*6)+1,base):
                    b,a=signal.iirnotch(hz,30,sr); y=signal.sosfiltfilt(signal.tf2sos(b,a),y,axis=0)
                actions.append(f"Notched {base} Hz mains hum and harmonics")
            if self.cb_hp.isChecked():
                hz=self.hp_freq.value(); sos=signal.butter(4,hz,btype='highpass',fs=sr,output='sos'); y=signal.sosfiltfilt(sos,y,axis=0); actions.append(f"Applied {hz} Hz high-pass filter")
            if self.cb_noise.isChecked():
                strength=self.noise_strength.value(); Y=y[:,None] if y.ndim==1 else y
                out=np.zeros_like(Y)
                for ch in range(Y.shape[1]):
                    f,t,Z=signal.stft(Y[:,ch],sr,nperseg=2048,noverlap=1536); mag=np.abs(Z); phase=np.exp(1j*np.angle(Z)); floor=np.percentile(mag,15,axis=1,keepdims=True); mask=np.clip((mag-strength*floor)/(mag+1e-12),.12,1.0); _,x=signal.istft(mag*mask*phase,sr,nperseg=2048,noverlap=1536); out[:min(len(x),len(out)),ch]=x[:len(out)]
                y=out[:,0] if af.y.ndim==1 else out; actions.append("Applied conservative spectral-gate noise reduction")
            if self.cb_norm.isChecked():
                target=10**(self.norm_db.value()/20); p=np.max(np.abs(y));
                if p>0: y*=target/p
                actions.append(f"Peak-normalized to {self.norm_db.value():.1f} dBFS")
            if self.cb_fade.isChecked():
                n=min(len(y)//2,max(1,int(sr*.005))); fade=np.linspace(0,1,n); y[:n]*=fade[:,None] if y.ndim==2 else fade; y[-n:]*=fade[::-1,None] if y.ndim==2 else fade[::-1]; actions.append("Applied 5 ms edge fades")
            af.processed=np.clip(y,-1,1).astype(np.float32)
            m=mono(af.processed); take=min(len(m),250000); idx=np.linspace(0,len(m)-1,take).astype(int); self.repair_plot.clear(); self.repair_plot.plot(idx/sr,m[idx],pen=pg.mkPen(width=1))
            self.repair_text.setPlainText("Processed preview created. Original file was not changed.\n\n"+"\n".join("• "+a for a in actions)+f"\n\nOriginal RMS: {rms_db(af.y):.2f} dBFS\nProcessed RMS: {rms_db(af.processed):.2f} dBFS")
        except Exception as e: QtWidgets.QMessageBox.critical(self,"Repair error",f"{e}\n\n{traceback.format_exc()}")
        finally: QtWidgets.QApplication.restoreOverrideCursor()

    def play(self,processed=False):
        af=self.current
        if not af:return
        if sd is None:
            QtWidgets.QMessageBox.information(self,"Playback unavailable","The sounddevice package could not access an audio output device. Export the preview and play it in your normal player."); return
        data=af.processed if processed else af.y
        if processed and data is None:
            QtWidgets.QMessageBox.information(self,"No processed preview","Click Build Processed Preview first."); return
        self.stop()
        try: sd.play(data,af.sr,blocking=False); self.statusBar().showMessage("Playing processed preview…" if processed else "Playing original…")
        except Exception as e: QtWidgets.QMessageBox.warning(self,"Playback failed",str(e))

    def stop(self):
        if sd is not None:
            try: sd.stop()
            except Exception: pass
        self.statusBar().showMessage("Stopped")

    def export(self):
        af=self.current
        if not af or af.processed is None:
            QtWidgets.QMessageBox.information(self,"Nothing to export","Build a processed preview first."); return
        stem=Path(af.path).stem+"_restored.wav"
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,"Export processed audio",str(Path(af.path).with_name(stem)),"WAV (*.wav);;FLAC (*.flac)")
        if not path:return
        try:
            subtype='PCM_24' if Path(path).suffix.lower()=='.wav' else None
            sf.write(path,af.processed,af.sr,subtype=subtype)
            self.statusBar().showMessage(f"Exported {path}")
        except Exception as e: QtWidgets.QMessageBox.critical(self,"Export failed",str(e))

    def closeEvent(self,e): self.stop(); e.accept()


def main():
    app=QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Audio Forensics Toolkit")
    pg.setConfigOptions(antialias=False, imageAxisOrder='row-major')
    win=AudioToolkit(); win.show(); sys.exit(app.exec())

if __name__=='__main__': main()
