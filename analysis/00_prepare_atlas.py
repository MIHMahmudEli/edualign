import subprocess,sys,os,io,re,json,zipfile,time,warnings
warnings.filterwarnings('ignore'); T0=time.time()
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score as auc, average_precision_score as ap, brier_score_loss as brier
def say(*a): print(f'[{time.time()-T0:.0f}s]',*a,flush=True)
def get(u,f):
    if not os.path.exists(f): subprocess.run(['curl','-sSL','--fail','--retry','4','-o',f,u],check=True)
    return f
def st():
    subprocess.run([sys.executable,'-m','pip','install','-q','sentence-transformers'],check=False)
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
def nscg(y):
    f=get(f'https://ncses.nsf.gov/822/assets/0/files/college_grads_{y}.zip',f'n{y}.zip'); z=zipfile.ZipFile(f); s=str(y)[2:]
    t=z.read(f'pcg{s}Public/Ldpcg{s}.sps').decode('latin-1'); v=t[t.upper().find('VALUE LABELS'):]
    def lab(c):
        m=re.search(r'(?:^|\n|/)\s*'+c+r'\s*\n?\s*((?:\s*"[^"]*"\s+"[^"]*")+)',v)
        return {a:b.split(':',1)[-1].strip().replace('\x96','-') for a,b in re.findall(r'"([^"]*)"\s+"([^"]*)"',m.group(1))} if m else {}
    d=pd.read_csv(z.open(f'pcg{s}Public/epcg{s}.csv'),dtype=str,keep_default_na=False); d.columns=d.columns.str.upper()
    d['SEX']=d['SEX_2023'] if 'SEX_2023' in d else d['GENDER']
    return d,{c:lab(c) for c in ('N2DGRMED','N3OCPR','N2BAMED')}
CAT=['DGRDG','HDRGN','SEX','RACETHM','EDDAD','EDMOM','CTZN','HCAPIN','COMCOLI','BTHUS','HDDGRUS']
def prep(d):
    d=d[d.OCEDRLP.isin(['1','2','3'])].copy(); num=lambda c:pd.to_numeric(d[c],errors='coerce')
    g=num('DGRYR').where(lambda s:s<2100); b=num('BIRYR'); ref=num('AGE')+b
    d['since']=(ref-g).clip(-1,60); d['age_at']=(g-b).clip(15,80); d['w']=num('WTSURVY')
    d['y3']=(d.OCEDRLP=='3').astype(int)
    return d.reset_index(drop=True)
def codes(d,cols,ref=None):
    ref=d if ref is None else ref; o={}
    for c in cols:
        if c in d and c in ref:
            m={k:i for i,k in enumerate(sorted(ref[c].astype(str).unique()))}; o[c]=d[c].astype(str).map(m).fillna(-1).astype(int)
    return pd.DataFrame(o)
def boot(y,p,q,grp=None,B=300,seed=0):
    r=np.random.default_rng(seed); y,p,q=map(np.asarray,(y,p,q)); D=[]
    if grp is not None:
        u,inv=np.unique(grp,return_inverse=True); idx=[np.where(inv==i)[0] for i in range(len(u))]
    for _ in range(B):
        i=r.integers(0,len(y),len(y)) if grp is None else np.concatenate([idx[k] for k in r.integers(0,len(u),len(u))])
        if 0<y[i].sum()<len(i): D.append(auc(y[i],p[i])-auc(y[i],q[i]))
    return f'{auc(y,p)-auc(y,q):+.4f} [{np.percentile(D,2.5):+.4f},{np.percentile(D,97.5):+.4f}]'
import lightgbm as lgb
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold,StratifiedKFold
def nn_(a): return a/np.linalg.norm(a,axis=1,keepdims=True).clip(1e-9)
def text(lab):
    m=st(); F=lab['N2DGRMED']; O=lab['N3OCPR']; fk,ok=list(F),list(O)
    ef=nn_(m.encode([F[k] for k in fk])); eo=nn_(m.encode([O[k] for k in ok]))
    nus=json.load(open(get('https://api.nusmods.com/v2/2025-2026/moduleInfo.json','nus.json'),encoding='utf-8'))
    nus=[x for x in nus if len(x.get('description') or '')>100 and x.get('semesterData')]
    ec=nn_(m.encode([x['title']+'. '+x['description'] for x in nus],batch_size=128)); et=nn_(m.encode([x['title'] for x in nus],batch_size=256))
    s=ef@(.5*ec+.5*et).T; cur=nn_(np.stack([ec[np.argsort(-r)[:15]].mean(0) for r in s]))
    z=zipfile.ZipFile(get('https://www.onetcenter.org/dl_files/database/db_30_0_text.zip','onet.zip'))
    oc=pd.read_csv(z.open('db_30_0_text/Occupation Data.txt'),sep='\t'); tk=pd.read_csv(z.open('db_30_0_text/Task Statements.txt'),sep='\t')
    eT=nn_(m.encode(oc.Title.tolist())); tm=pd.DataFrame(m.encode(tk.Task.tolist(),batch_size=256)).groupby(tk['O*NET-SOC Code'].values).mean()
    has=oc['O*NET-SOC Code'].isin(tm.index).values; q=oc[has]; r=eo@eT[has].T; top=[np.argsort(-x)[:4] for x in r]
    job=nn_(np.stack([tm.loc[q['O*NET-SOC Code'].iloc[t]].values.mean(0) for t in top])); say('courses',len(nus),'occupations',len(q))
    say('field->courses',[(F[fk[i]][:35],[nus[j]['title'][:35] for j in np.argsort(-s[i])[:3]]) for i in (5,40,90)])
    say('job->O*NET',[(O[ok[i]][:35],q.Title.iloc[top[i][:2]].tolist()) for i in (5,40,90)])
    return dict(fk={k:i for i,k in enumerate(fk)},ok={k:i for i,k in enumerate(ok)},ef=ef,eo=eo,cur=cur,job=job,top=[q['O*NET-SOC Code'].iloc[t].tolist() for t in top],F=F,O=O)
def pcs(a): return PCA(24,random_state=0).fit_transform(a)
def build(d,t,task):
    fi=d.N2DGRMED.map(t['fk']).fillna(0).astype(int).values; oi=d.N3OCPR.map(t['ok']).fillna(0).astype(int).values
    A=pd.concat([codes(d,CAT),d[['since','age_at']],codes(d,['NDGMEMG'])],axis=1); B=pd.concat([A,codes(d,['N2DGRMED'])],axis=1)
    ft=pd.DataFrame(pcs(t['ef'])[fi]).add_prefix('ft'); cu=pd.DataFrame(pcs(t['cur'])[fi]).add_prefix('cu')
    if task=='T1': C=pd.concat([B,ft],axis=1); D=pd.concat([C,cu],axis=1)
    else:
        mo=codes(d,['N2OCPRMG']); A=pd.concat([A,mo],axis=1); B=pd.concat([B,mo,codes(d,['N3OCPR'])],axis=1); sim=lambda a,b:(t[a][fi]*t[b][oi]).sum(1)
        C=pd.concat([B,ft,pd.DataFrame(pcs(t['eo'])[oi]).add_prefix('ot'),pd.DataFrame({'sim_title':sim('ef','eo')})],axis=1)
        D=pd.concat([C,cu,pd.DataFrame(pcs(t['job'])[oi]).add_prefix('jb'),pd.DataFrame({'sim_cur_job':sim('cur','job'),'sim_f_job':sim('ef','job'),'sim_cur_o':sim('cur','eo')})],axis=1)
    return dict(A_broad=A,B_codes=B,C_titles=C,D_evidence=D),fi,oi
ALLC=CAT+['NDGMEMG','N2DGRMED','N2OCPRMG','N3OCPR']
def lgbm(X,y,tr,te,seed=0):
    c=[k for k in X if k in ALLC]
    m=lgb.LGBMClassifier(n_estimators=350,learning_rate=.04,num_leaves=31,min_child_samples=60,colsample_bytree=.6,subsample=.8,subsample_freq=1,cat_smooth=30,reg_lambda=5,verbose=-1,random_state=seed)
    m.fit(X.iloc[tr],y[tr],categorical_feature=c); return m.predict_proba(X.iloc[te])[:,1]
def logit(X,y,tr,te):
    from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import OneHotEncoder,StandardScaler
    from sklearn.compose import make_column_transformer as mct; from sklearn.pipeline import make_pipeline as mp
    c=[k for k in X if k in ALLC]; n=[k for k in X if k not in c]; Z=X.copy(); Z[n]=Z[n].fillna(Z[n].iloc[tr].median())
    return mp(mct((OneHotEncoder(handle_unknown='ignore'),c),(StandardScaler(),n)),LogisticRegression(C=.3,max_iter=400)).fit(Z.iloc[tr],y[tr]).predict_proba(Z.iloc[te])[:,1]
import torch,torch.nn as tn,torch.nn.functional as Fn
torch.set_num_threads(4)
class Net(tn.Module):
    def __init__(s,kind,cards,nn,t,task):
        super().__init__(); s.kind,s.task=kind,task; h=64; s.em=tn.ModuleList([tn.Embedding(c+2,8) for c in cards])
        s.tab=tn.Sequential(tn.Linear(8*len(cards)+nn,128),tn.ReLU(),tn.Dropout(.2),tn.Linear(128,h),tn.ReLU())
        for n in ('ef','eo','cur','job'): s.register_buffer(n,torch.tensor(t[n],dtype=torch.float32))
        dm=t['ef'].shape[1]; P=lambda:tn.Sequential(tn.Linear(dm,h),tn.Tanh(),tn.Dropout(.2)); s.pf,s.po,s.pc,s.pj=P(),P(),P(),P()
        s.txt=tn.Sequential(tn.Linear(4*h+3 if task=='T2' else 2*h,h),tn.ReLU(),tn.Dropout(.2)); s.o1=tn.Linear(h,1); s.o2=tn.Linear(h,1)
        s.gate=tn.Sequential(tn.Linear(2*h,32),tn.ReLU(),tn.Linear(32,1)); s.cat=tn.Sequential(tn.Linear(2*h,h),tn.ReLU(),tn.Linear(h,1))
    def forward(s,c,n,f,o):
        a=s.tab(torch.cat([e(c[:,i]+1) for i,e in enumerate(s.em)]+[n],1))
        if s.kind=='tab': return s.o1(a)[:,0]
        F,C=s.pf(s.ef[f]),s.pc(s.cur[f])
        if s.task=='T2':
            O,J=s.po(s.eo[o]),s.pj(s.job[o]); sm=lambda u,v:(u*v).sum(1,True)*5
            z=torch.cat([F*O,C*J,(F-O).abs(),O,sm(s.ef[f],s.eo[o]),sm(s.cur[f],s.job[o]),sm(s.ef[f],s.job[o])],1)
        else: z=torch.cat([F,C],1)
        b=s.txt(z)
        if s.kind=='concat': return s.cat(torch.cat([a,b],1))[:,0]
        g=torch.sigmoid(s.gate(torch.cat([a,b],1))); return (g*s.o1(a)+(1-g)*s.o2(b))[:,0]
def net(kind,X,y,tr,te,fi,oi,t,task,seeds=(0,1),ep=7):
    c=[k for k in X if k in ALLC]; n=['since','age_at']; C=torch.tensor(X[c].values).long(); N=X[n].fillna(X[n].iloc[tr].median())
    N=torch.tensor(((N-N.iloc[tr].mean())/N.iloc[tr].std()).values,dtype=torch.float32); f,o,Y=torch.tensor(fi),torch.tensor(oi),torch.tensor(y,dtype=torch.float32); P=0; TR=torch.tensor(tr)
    for j in range(C.shape[1]):
        seen=torch.zeros(int(C[:,j].max())+2,dtype=torch.bool); seen[C[TR,j]+1]=True; C[:,j]=torch.where(seen[C[:,j]+1],C[:,j],torch.tensor(-1))
    cards=[int(C[:,i].max())+1 for i in range(C.shape[1])]
    for sd in seeds:
        torch.manual_seed(sd); m=Net(kind,cards,2,t,task); op=torch.optim.AdamW(m.parameters(),1.5e-3,weight_decay=1e-3)
        for e in range(ep):
            m.train()
            for b in TR[torch.randperm(len(TR))].split(512):
                cb=C[b].clone(); cb[torch.rand(cb.shape)<.08]=-1
                L=Fn.binary_cross_entropy_with_logits(m(cb,N[b],f[b],o[b]),Y[b]); op.zero_grad(); L.backward(); op.step()
        m.eval()
        with torch.no_grad(): P=P+torch.cat([torch.sigmoid(m(C[b],N[b],f[b],o[b])) for b in torch.tensor(te).split(4096)]).numpy()/len(seeds)
    return P
def ece(y,p):
    b=np.clip((p*15).astype(int),0,14); return sum((b==i).mean()*abs(y[b==i].mean()-p[b==i].mean()) for i in range(15) if (b==i).any())
def run(name,d,y,XS,fi,oi,t,task,folds,grp=None):
    B=XS['B_codes']; R={}; idx=np.concatenate([te for _,te in folds])
    fn={'LGBM_'+k:(lambda tr,te,k=k:lgbm(XS[k],y,tr,te)) for k in XS}; fn['LOGIT_B']=lambda tr,te:logit(B,y,tr,te)
    for k in ('tab','concat','gated'): fn['NN_'+k]=lambda tr,te,k=k:net(k,B,y,tr,te,fi,oi,t,task)
    for k,f in fn.items(): R[k]=np.concatenate([f(tr,te) for tr,te in folds])
    R['FUSION']=.5*R['NN_gated']+.5*R['LGBM_D_evidence']; Y=y[idx]; w=d.w.values[idx]
    for k,p in R.items(): say(name,f'{k:16s} AUC {auc(Y,p):.4f} weighted {auc(Y,p,sample_weight=w):.4f} AP {ap(Y,p):.4f} Brier {brier(Y,p):.4f} ECE {ece(Y,p):.4f}')
    g=None if grp is None else grp[idx]
    for a,b in (('LGBM_C_titles','LGBM_B_codes'),('LGBM_D_evidence','LGBM_C_titles'),('NN_gated','LGBM_B_codes'),('NN_gated','NN_concat'),('FUSION','LGBM_B_codes'),('FUSION','LGBM_D_evidence')): say(name,'DIFF',a,'-',b,boot(Y,R[a],R[b],g))

D=get('https://ndownloader.figshare.com/files/45720150','dwa.gz'); I=pd.read_csv(get('https://ndownloader.figshare.com/files/48739198','ify.gz'),compression='gzip')
say('atlas by year',I[I.year>=2010].groupby('year').syllabi_cnt.agg(['size','sum']).to_dict()); I=I[I.year>=2010].set_index('id'); S={}; W={}
for ch in pd.read_csv(D,compression='gzip',chunksize=20000):
    ch=ch.set_index('id'); ch=ch[ch.index.isin(I.index)]; j=I.loc[ch.index]; w=np.sqrt(j.syllabi_cnt.values); cols=list(ch.columns); v=ch.values.astype('float32').clip(0)
    for f in j.field_name.unique():
        k=(j.field_name==f).values; S[f]=S.get(f,0)+(v[k]*w[k,None]).sum(0); W[f]=W.get(f,0)+w[k].sum()
nf=sorted(S); V=np.stack([S[f]/W[f] for f in nf]); say('atlas profile',V.shape); R=V/V.sum(1,keepdims=True); R=(R/R.mean(0).clip(1e-9)).clip(1e-3)
pd.DataFrame(V,index=nf,columns=cols).to_csv('atlas_field_dwa.csv.gz')
d,lab=nscg(2023); d=prep(d); t=text(lab); y=d.y3.values
s=t['ef']@nn_(st().encode(nf)).T; fm=s.argmax(1); say('field map',[(list(t['F'].values())[i][:40],nf[fm[i]],round(float(s[i].max()),2)) for i in range(0,137,6)])
z=zipfile.ZipFile('onet.zip'); td=pd.read_csv(z.open('db_30_0_text/Tasks to DWAs.txt'),sep='\t'); ci={c.strip():i for i,c in enumerate(cols)}; rf=pd.read_csv(z.open('db_30_0_text/DWA Reference.txt'),sep='\t').set_index('DWA ID')['DWA Title']; td['i']=td['DWA ID'].map(rf).str.strip().map(ci); say('DWA titles matched',td.i.notna().mean())
g=td.dropna(subset=['i']).groupby('O*NET-SOC Code').i.apply(lambda q:sorted(set(q.astype(int)))); rows=[sorted({i for c in tp if c in g.index for i in g[c]}) for tp in t['top']]
Al=np.array([[np.log(R[fm[f],r]).mean() if r else 0 for r in rows] for f in range(len(fm))]); A2=np.array([[V[fm[f],r].mean() if r else 0 for r in rows] for f in range(len(fm))])
X,fi,oi=build(d,t,'T2'); E=pd.DataFrame({'atlas_rca':Al[fi,oi],'atlas_raw':A2[fi,oi]}); say('score alone AUC: atlas',auc(y,-E.atlas_rca),'titles',auc(y,-X['C_titles'].sim_title),'courses-tasks',auc(y,-X['D_evidence'].sim_cur_job))
for nm,c in (('unseen_field',d.N2DGRMED.values),('unseen_job',d.N3OCPR.values),('unseen_pair',(d.N2DGRMED+d.N3OCPR).values)):
    fo=list(GroupKFold(5).split(d,y,c)); ix=np.concatenate([b for _,b in fo]); P={}
    for k,Z in (('B',X['B_codes']),('B+atlas',pd.concat([X['B_codes'],E],axis=1)),('B+title',X['B_codes'].assign(s=X['C_titles'].sim_title)),('D',X['D_evidence']),('D+atlas',pd.concat([X['D_evidence'],E],axis=1))):
        P[k]=np.concatenate([lgbm(Z,y,a,b) for a,b in fo]); say(nm,k,'AUC',round(auc(y[ix],P[k]),4),'AP',round(ap(y[ix],P[k]),4))
    say(nm,'B+atlas-B',boot(y[ix],P['B+atlas'],P['B'],c[ix]),'D+atlas-D',boot(y[ix],P['D+atlas'],P['D'],c[ix]))
