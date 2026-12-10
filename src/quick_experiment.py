#!/usr/bin/env python3
"""
D10 Quick Experiment: HuGaDB→LTMM Domain Adaptation
- Source: HuGaDB RT segment (lab) walking vs non-walking
- Target: LTMM (community) walking detection
- Compare: Zero-shot vs CORAL aligned vs supervised
"""
import json, time, warnings
import numpy as np, pandas as pd
from pathlib import Path
import wfdb
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.manifold import TSNE
from scipy import signal as scipy_signal
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore')

ROOT=Path(__file__).parent.parent
HUGADB=ROOT/'data'/'hugadb'; LTMM=ROOT/'data'/'ltmm'
RESULTS_DIR=ROOT/'results'; RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR=ROOT/'figures'; FIGURES_DIR.mkdir(exist_ok=True)

HFS=60; LFS=100; WIN_S=5; WALK_VAR=0.02; LOAD_H=1

def feat_win(w,fs):
    feats=[]
    for ch in range(min(3,w.shape[1])):
        sig=w[:,ch]; fr,psd=scipy_signal.welch(sig,fs=fs,nperseg=min(len(sig),256))
        tot=np.sum(psd)+1e-10
        feats+=[np.sum(psd[(fr>=0.5)&(fr<=3.5)])/tot, fr[np.argmax(psd)],
                np.sqrt(np.mean(sig**2)), np.std(sig)]
    mag=np.sqrt(np.sum(w[:,:3]**2,axis=1))
    feats+=[np.mean(mag),np.std(mag)]
    v=w[:,0]-w[:,0].mean()
    ac=np.correlate(v,v,'full'); ac=ac[len(ac)//2:]/(ac[len(ac)//2]+1e-10)
    sub=ac[int(0.4*fs):int(2.5*fs)]
    pks=[i for i in range(1,len(sub)-1) if sub[i]>sub[i-1] and sub[i]>sub[i+1]]
    feats.append(float(sub[pks[0]]) if pks else 0.5)
    return np.array(feats,dtype=np.float32)

def load_hugadb_src():
    X,y=[],[]; WIN=WIN_S*HFS
    for f in sorted(HUGADB.glob('*.txt')):
        nm=f.stem.lower(); parts=nm.split('_')
        if len(parts)<3: continue
        act='_'.join(parts[2:])
        if 'walking' in act: lbl=1
        elif 'standing' in act or 'sitting' in act: lbl=0
        else: continue
        try: df=pd.read_csv(str(f),sep='\t',comment='#')
        except: continue
        if df.shape[1]<18: continue
        rt=df.iloc[:,12:18].values.astype(np.float32)
        # rearrange: z→v, x→ml, y→ap
        sig6=np.stack([rt[:,2],rt[:,0],rt[:,1],rt[:,3],rt[:,4],rt[:,5]],axis=1)
        for ws in range(0,len(sig6)-WIN,WIN):
            w=sig6[ws:ws+WIN]
            X.append(feat_win(w,HFS)); y.append(lbl)
    X=np.nan_to_num(np.array(X),nan=0.,posinf=0.,neginf=0.); y=np.array(y)
    print(f"  HuGaDB: {X.shape} walk={np.sum(y==1)} nonwalk={np.sum(y==0)}")
    return X,y

def load_ltmm_tgt():
    X,yp,subjs=[],[],[]; WIN=WIN_S*LFS; MS=int(LOAD_H*3600*LFS)
    for hea in sorted(LTMM.glob('*.hea')):
        nm=hea.stem
        try: rec=wfdb.rdrecord(str(LTMM/nm),sampto=MS); sig=rec.p_signal.astype(np.float32)
        except: continue
        for ws in range(0,len(sig)-WIN,WIN):
            w=sig[ws:ws+WIN]
            var=np.var(w[:,0]); fr,psd=scipy_signal.welch(w[:,0],fs=LFS,nperseg=min(WIN,512))
            wp=np.sum(psd[(fr>=0.5)&(fr<=3.5)])/(np.sum(psd)+1e-10)
            pl=1 if var>WALK_VAR and wp>0.2 else 0
            X.append(feat_win(w,LFS)); yp.append(pl); subjs.append(nm)
    X=np.nan_to_num(np.array(X),nan=0.,posinf=0.,neginf=0.); yp=np.array(yp)
    print(f"  LTMM: {X.shape} walk={np.sum(yp==1)} nonwalk={np.sum(yp==0)}")
    return X,yp,subjs

def coral(Xs,Xt):
    def csqrt(X):
        C=np.cov(X.T)+1e-8*np.eye(X.shape[1]); v,e=np.linalg.eigh(C)
        return e@np.diag(np.sqrt(np.maximum(v,1e-10)))@e.T
    def cinvsqrt(X):
        C=np.cov(X.T)+1e-8*np.eye(X.shape[1]); v,e=np.linalg.eigh(C)
        return e@np.diag(1./np.sqrt(np.maximum(v,1e-10)))@e.T
    return (Xs-Xs.mean(0))@cinvsqrt(Xs)@csqrt(Xt)+Xt.mean(0)

def main():
    print("="*60); print("D10 HuGaDB→LTMM Domain Adaptation Quick Experiment"); print("="*60)
    print("\n[1/4] Load source (HuGaDB)..."); t0=time.time()
    Xs,ys=load_hugadb_src(); print(f"  {time.time()-t0:.1f}s")
    print("\n[2/4] Load target (LTMM)..."); t0=time.time()
    Xt,yt,subjs=load_ltmm_tgt(); print(f"  {time.time()-t0:.1f}s")
    if len(Xs)<20 or len(Xt)<20: print("❌ Too few samples"); return

    fd=min(Xs.shape[1],Xt.shape[1]); Xs=Xs[:,:fd]; Xt=Xt[:,:fd]
    sc=StandardScaler(); Xsn=sc.fit_transform(Xs)

    # A: zero-shot
    Xt_sc=sc.transform(Xt)
    rf=RandomForestClassifier(100,random_state=42,n_jobs=-1); rf.fit(Xsn,ys)
    pz=rf.predict(Xt_sc); az=accuracy_score(yt,pz); fz=f1_score(yt,pz,average='binary',zero_division=0)
    print(f"\n[3/4] Zero-shot: Acc={az:.3f} F1={fz:.3f}")

    # B: CORAL
    sc2=StandardScaler(); Xt2=sc2.fit_transform(Xt)
    Xsc=coral(Xsn,Xt2)
    rf2=RandomForestClassifier(100,random_state=42,n_jobs=-1); rf2.fit(Xsc,ys)
    pc=rf2.predict(Xt2); ac=accuracy_score(yt,pc); fc=f1_score(yt,pc,average='binary',zero_division=0)
    print(f"CORAL: Acc={ac:.3f} F1={fc:.3f}")

    # C: supervised LOO by subject
    us=sorted(set(subjs)); sp,st=[],[]
    for ts in us:
        tem=np.array([s==ts for s in subjs]); trm=~tem
        if trm.sum()<10: continue
        sc3=StandardScaler(); xtr=sc3.fit_transform(Xt[trm]); xte=sc3.transform(Xt[tem])
        clf=RandomForestClassifier(50,random_state=42); clf.fit(xtr,yt[trm])
        sp.extend(clf.predict(xte).tolist()); st.extend(yt[tem].tolist())
    ass=accuracy_score(st,sp); fss=f1_score(st,sp,average='binary',zero_division=0)
    print(f"Supervised LOO: Acc={ass:.3f} F1={fss:.3f}")

    print("\n[4/4] Saving...")
    with open(RESULTS_DIR/'quick_results.json','w') as fp:
        json.dump({'experiment':'D10_quick','source':'HuGaDB','target':'LTMM',
                   'zero_shot':{'acc':round(az,4),'f1':round(fz,4)},
                   'coral':{'acc':round(ac,4),'f1':round(fc,4)},
                   'supervised_loo':{'acc':round(ass,4),'f1':round(fss,4)},
                   'delta_f1_coral':round(fc-fz,4)},fp,indent=2)

    # Fig1: bar comparison
    fig,ax=plt.subplots(figsize=(8,4))
    cfg=['Zero-Shot','CORAL Aligned','Supervised LOO']
    fv=[fz,fc,fss]; av=[az,ac,ass]
    x=np.arange(3); w=0.35
    b1=ax.bar(x-w/2,fv,w,label='F1',color=['#EF5350','#FF8A65','#42A5F5'],alpha=0.9)
    b2=ax.bar(x+w/2,av,w,label='Acc',color=['#B71C1C','#E64A19','#1565C0'],alpha=0.6)
    for b in list(b1)+list(b2): ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.01,f'{b.get_height():.3f}',ha='center',va='bottom',fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(cfg); ax.set_ylim(0,1.1); ax.legend()
    ax.set_title('D10: Lab→Community Domain Adaptation\nHuGaDB (RT) → LTMM Walking Detection')
    plt.tight_layout(); fig.savefig(FIGURES_DIR/'domain_gap_quick.png',dpi=150); plt.close()

    # Fig2: t-SNE
    print("  t-SNE..."); rng=np.random.default_rng(42)
    ns=min(300,len(Xsn)); nt2=min(300,len(Xt2))
    si=rng.choice(len(Xsn),ns,replace=False); ti2=rng.choice(len(Xt2),nt2,replace=False)
    Xv=np.concatenate([Xsn[si],Xt2[ti2]]); dl=np.array(['HuGaDB']*ns+['LTMM']*nt2)
    emb=TSNE(2,random_state=42,perplexity=30,max_iter=300).fit_transform(Xv)
    fig,ax=plt.subplots(figsize=(7,5))
    for lab,col in [('HuGaDB','#1565C0'),('LTMM','#E64A19')]:
        m=dl==lab; ax.scatter(emb[m,0],emb[m,1],s=8,alpha=0.5,label=lab,c=col)
    ax.legend(); ax.set_title('D10: t-SNE Source vs Target (Before CORAL)'); ax.set_xlabel('t-SNE 1'); ax.set_ylabel('t-SNE 2')
    plt.tight_layout(); fig.savefig(FIGURES_DIR/'tsne_source_target_quick.png',dpi=150); plt.close()

    print(f"\n  Zero-shot F1={fz:.4f} → CORAL F1={fc:.4f} (Δ={fc-fz:+.4f}) | Supervised={fss:.4f}"); print("Done!")

if __name__=='__main__': main()
