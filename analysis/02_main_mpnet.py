import subprocess,sys,os,io,re,json,zipfile,time,warnings
warnings.filterwarnings('ignore'); T0=time.time()
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score as auc, average_precision_score as ap, brier_score_loss as brier
def say(*a): print(f'[{time.time()-T0:.0f}s]',*a,flush=True)
def uniq(n):  # one entry for each distinct pair of title and description
    o={}
    for x in n: o.setdefault((x['title'].strip(),x['description'].strip()),x)
    print('catalogue',len(n),'distinct',len(o),flush=True); return list(o.values())
def idx(c,m):  # position of every code; unmatched codes are an error
    v=c.map(m); assert v.notna().all(),c[v.isna()].unique(); return v.astype(int).values
def versions():
    import importlib.metadata as im,platform
    print('VERSIONS python',platform.python_version(),*[f'{k} {im.version(k)}' for k in ('numpy','pandas','scipy','scikit-learn','lightgbm','catboost','torch','transformers','sentence-transformers','statsmodels') if any(d.metadata['Name']==k for d in im.distributions())],flush=True)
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
    return d,{c:lab(c) for c in ('N2DGRMED','N3OCPR','N2BAMED','RACETHM','HCAPIN','SEX_2023')}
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

subprocess.run([sys.executable,'-m','pip','install','-q','statsmodels'],check=False)
import lightgbm as lgb
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold,StratifiedKFold
def nn_(a): return a/np.linalg.norm(a,axis=1,keepdims=True).clip(1e-9)
def text(lab):
    m=st(); F=lab['N2DGRMED']; O=lab['N3OCPR']; fk,ok=list(F),list(O)
    ef=nn_(m.encode([F[k] for k in fk])); eo=nn_(m.encode([O[k] for k in ok]))
    nus=json.load(open(get('https://api.nusmods.com/v2/2025-2026/moduleInfo.json','nus.json'),encoding='utf-8'))
    nus=uniq([x for x in nus if len(x.get('description') or '')>100 and x.get('semesterData')])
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
    fi=idx(d.N2DGRMED,t['fk']); oi=idx(d.N3OCPR,t['ok'])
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

# Course-to-task model. Plan fixed before results:
# primary comparison = c2t_drop vs concat_drop (AUC, paired cluster bootstrap); all networks share inputs, epochs, early stopping and seeds.
import itertools
DEV='cpu'
try:
    if torch.cuda.is_available(): (torch.ones(2,2).cuda()@torch.ones(2,2).cuda()).sum().item(); DEV='cuda'
except Exception as e: say('gpu unusable',repr(e)[:100])
say('device',DEV,torch.__version__); K,MT=24,32
def evidence(lab):
    m=st(); F,O=lab['N2DGRMED'],lab['N3OCPR']; fk,ok=list(F),list(O); enc=lambda x:nn_(m.encode(x,batch_size=256))
    ef,eo=enc([F[k] for k in fk]),enc([O[k] for k in ok])
    nus=json.load(open(get('https://api.nusmods.com/v2/2025-2026/moduleInfo.json','nus.json'),encoding='utf-8')); nus=uniq([x for x in nus if len(x.get('description') or '')>100 and x.get('semesterData')])
    ec=enc([x['title']+'. '+x['description'] for x in nus]); et=enc([x['title'] for x in nus]); s=ef@(.5*ec+.5*et).T; ci=np.argsort(-s,1)[:,:K]; CS=ec[ci]
    z=zipfile.ZipFile(get('https://www.onetcenter.org/dl_files/database/db_30_0_text.zip','onet.zip')); rd=lambda f:pd.read_csv(z.open(f'db_30_0_text/{f}.txt'),sep='\t'); key='O*NET-SOC Code'
    oc,tk,kn=rd('Occupation Data'),rd('Task Statements'),rd('Knowledge'); kn=kn[kn['Scale ID']=='IM'].pivot_table(index=key,columns='Element ID',values='Data Value'); q=oc[oc[key].isin(tk[key])&oc[key].isin(kn.index)].reset_index(drop=True)
    eq=enc(q.Title.tolist()); tv=enc(tk.Task.tolist()); by={c:np.where(tk[key].values==c)[0] for c in q[key]}; r=eo@eq.T; TS=np.zeros((len(ok),MT,ef.shape[1]),'float32'); tt=[]; J=[]
    for i in range(len(ok)):
        top=np.argsort(-r[i])[:4]; ix=[x for grp in itertools.zip_longest(*[by[q[key][t]] for t in top]) for x in grp if x is not None][:MT]; ix=(ix*MT)[:MT]; TS[i]=tv[ix]; tt.append([tk.Task.iloc[x] for x in ix]); J.append(kn.loc[q[key][top]].values.mean(0))
    J=np.array(J); mu,sd=kn.values.mean(0),kn.values.std(0); FK=np.stack([kn.loc[q[key][np.argsort(-x)[:10]]].values.mean(0) for x in ef@eq.T])
    cor=np.corrcoef((FK-mu)/sd,(J-mu)/sd)[:len(fk),len(fk):]; say('courses',len(nus),'tasks',len(tk))
    return dict(fk={k:i for i,k in enumerate(fk)},ok={k:i for i,k in enumerate(ok)},ef=ef,eo=eo,cur=nn_(CS.mean(1)),job=nn_(TS.mean(1)),CS=CS,TS=TS,F=F,O=O,kn=cor,ctitle=[[nus[j]['title'] for j in a] for a in ci],ttext=tt)
class C2T(tn.Module):
    def __init__(s,kind,cards,t):
        super().__init__(); s.kind=kind; h=64; s.em=tn.ModuleList([tn.Embedding(c+2,8) for c in cards]); s.tab=tn.Sequential(tn.Linear(8*len(cards)+2,128),tn.ReLU(),tn.Dropout(.2),tn.Linear(128,h),tn.ReLU())
        TS=t['TS']; TS=TS[np.random.default_rng(1).permutation(len(TS))] if kind=='wrongtask' else TS
        for n,v in dict(ef=t['ef'],eo=t['eo'],CS=t['CS'],TS=TS,cur=t['cur'],job=nn_(TS.mean(1))).items(): s.register_buffer(n,torch.tensor(v,dtype=torch.float32))
        dm=t['ef'].shape[1]; P=lambda:tn.Sequential(tn.Linear(dm,h),tn.Tanh(),tn.Dropout(.2)); s.pf,s.po,s.pc,s.pj=P(),P(),P(),P(); s.txt=tn.Sequential(tn.Linear(4*h+3,h),tn.ReLU(),tn.Dropout(.2)); k=2*h
        if kind!='concat':
            s.qc,s.qt=P(),P(); s.cmp=tn.Sequential(tn.Linear(3*h,h),tn.ReLU()); s.at,s.ac=tn.Linear(2*h,1),tn.Linear(2*h,1); s.st=tn.Linear(6,16); s.lt=tn.Parameter(torch.tensor(2.)); k+=2*h+16
        s.out=tn.Sequential(tn.Linear(k,h),tn.ReLU(),tn.Dropout(.1),tn.Linear(h,1))
    def cross(s,f,o):
        C,T=s.CS[f],s.TS[o]; c,t=s.qc(C),s.qt(T); R=torch.bmm(C,T.transpose(1,2)); hf,ho=s.pf(s.ef[f])[:,None],s.po(s.eo[o])[:,None]
        if s.kind=='nocross': tc,ct=c.mean(1,True).expand_as(t),t.mean(1,True).expand_as(c); S=R.mean((1,2))[:,None].repeat(1,6)
        else:
            A=(torch.bmm(Fn.normalize(c,dim=-1),Fn.normalize(t,dim=-1).transpose(1,2))+R)*s.lt.exp(); tc=torch.bmm(A.softmax(1).transpose(1,2),c); ct=torch.bmm(A.softmax(2),t); a,b=R.max(1)[0],R.max(2)[0]; S=torch.stack([a.mean(1),b.mean(1),a.std(1),a.min(1)[0],a.max(1)[0],R.mean((1,2))],1)
        zt=s.cmp(torch.cat([t*tc,(t-tc).abs(),t],-1)); zc=s.cmp(torch.cat([c*ct,(c-ct).abs(),c],-1)); wt=s.at(torch.cat([zt,ho.expand_as(zt)],-1)).softmax(1); wc=s.ac(torch.cat([zc,hf.expand_as(zc)],-1)).softmax(1)
        return torch.cat([(wt*zt).sum(1),(wc*zc).sum(1),torch.tanh(s.st(S*5))],1)
    def forward(s,c,n,f,o):
        a=s.tab(torch.cat([e(c[:,i]+1) for i,e in enumerate(s.em)]+[n],1)); F,C,O,J=s.pf(s.ef[f]),s.pc(s.cur[f]),s.po(s.eo[o]),s.pj(s.job[o]); sm=lambda u,v:(u*v).sum(1,True)*5
        z=[a,s.txt(torch.cat([F*O,C*J,(F-O).abs(),O,sm(s.ef[f],s.eo[o]),sm(s.cur[f],s.job[o]),sm(s.ef[f],s.job[o])],1))]
        if s.kind!='concat':
            u,inv=torch.unique(f*1000+o,return_inverse=True); z.append(s.cross(torch.div(u,1000,rounding_mode='floor'),u%1000)[inv])
        return s.out(torch.cat(z,1))[:,0]
class Data:
    def __init__(s,X,y,fi,oi):
        s.c=[k for k in X if k in ALLC]; s.C=torch.tensor(X[s.c].values).long(); s.N=torch.tensor(X[['since','age_at']].astype(float).values,dtype=torch.float32); s.Y=torch.tensor(y,dtype=torch.float32).to(DEV); s.f,s.o=torch.tensor(fi).to(DEV),torch.tensor(oi).to(DEV); s.y=y; s.cards=[int(s.C[:,i].max())+1 for i in range(s.C.shape[1])]
    def fold(s,tr):
        C=s.C.clone(); TR=torch.tensor(tr)
        for j in range(C.shape[1]):
            seen=torch.zeros(int(C[:,j].max())+2,dtype=torch.bool); seen[C[TR,j]+1]=True; C[:,j]=torch.where(seen[C[:,j]+1],C[:,j],torch.tensor(-1))
        N=s.N.clone(); med=N[TR].nanmedian(0)[0]; N=torch.where(torch.isnan(N),med,N); return C.to(DEV),((N-N[TR].mean(0))/N[TR].std(0)).to(DEV)
def fit(kind,drop,D,t,tr,va,te,seed,ep=12,pat=3):
    torch.manual_seed(seed); C,N=D.fold(tr); m=C2T(kind,D.cards,t).to(DEV); op=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-3); TR=torch.tensor(tr,device=DEV); p=torch.full((len(D.c),),.08,device=DEV)
    if drop:
        for j,c in enumerate(D.c): p[j]={'N2DGRMED':.5,'N3OCPR':.5,'NDGMEMG':.25,'N2OCPRMG':.25}.get(c,.08)
    def pred(ix):
        m.eval()
        with torch.no_grad(): return torch.cat([torch.sigmoid(m(C[b],N[b],D.f[b],D.o[b])) for b in torch.tensor(ix,device=DEV).split(8192)]).cpu().numpy()
    best,bad,out,be=9,0,None,0
    for e in range(ep):
        m.train()
        for b in TR[torch.randperm(len(TR),device=DEV)].split(1024):
            cb=torch.where(torch.rand(C[b].shape,device=DEV)<p,-1,C[b]); L=Fn.binary_cross_entropy_with_logits(m(cb,N[b],D.f[b],D.o[b]),D.Y[b]); op.zero_grad(); L.backward(); op.step()
        q=np.clip(pred(va),1e-6,1-1e-6); v=-(D.y[va]*np.log(q)+(1-D.y[va])*np.log(1-q)).mean()
        if v<best: best,bad,out,be=v,0,pred(te),e
        else:
            bad+=1
            if bad>=pat: break
    return out,be
NETS=[('concat',0),('concat',1),('c2t',0),('c2t',1),('nocross',1),('wrongtask',1)]
def grp_folds(g,k,r):
    u=np.unique(g); r.shuffle(u); return [np.isin(g,x) for x in np.array_split(u,k)]
def splits(kind,d,rep):
    r=np.random.default_rng(100+rep); F,O,G=d.N2DGRMED.values,d.N3OCPR.values,d.N2OCPRMG.values
    def cut(tm,*gs):
        keep=np.ones(len(d),bool)
        for g in gs: keep&=~np.isin(g,np.unique(g[tm])) if tm.any() else True
        return keep
    if kind=='both':
        a,b=grp_folds(F,4,r),grp_folds(O,4,r); T=[(~a[i]&~b[(i+s)%4],a[i]&b[(i+s)%4]) for s in range(4) for i in range(4)]; gs=(F,O)
    else: g={'field':F,'job':O,'family':G}[kind]; T=[(~x,x) for x in grp_folds(g,min(5,len(np.unique(g))),r)]; gs=(g,)
    for tr,te in T:
        ix=np.where(tr)[0]; v=np.zeros(len(d),bool)
        if kind=='both': vf=grp_folds(F[ix],8,r)[0]; vo=grp_folds(O[ix],8,r)[0]; v[ix[vf|vo]]=True
        elif kind=='family': vo=grp_folds(O[ix],8,r)[0]; v[ix[vo]]=True
        else: v[ix[grp_folds(gs[0][ix],8,r)[0]]]=True
        yield np.where(tr&~v)[0],np.where(v)[0],np.where(te)[0]
def main(kinds,reps=2,seeds=3):
    d,lab=nscg(2023); d=prep(d); t=evidence(lab); y=d.y3.values; X,fi,oi=build(d,t,'T2'); D=Data(X['B_codes'],y,fi,oi); kn=t['kn'][fi,oi]; w=d.w.values; say('n',len(d),'families',d.N2OCPRMG.nunique(),'knowledge baseline alone AUC',round(auc(y,-kn),4)); XE=X['D_evidence'].assign(kn=kn); XK=X['A_broad'].assign(kn=kn)
    tr,va,te=next(splits(kinds[0],d,9))
    for k,dr in NETS: T=time.time(); fit(k,dr,D,t,tr[:4000],va[:2000],te[:2000],0,ep=1); say('smoke',k,round(time.time()-T,1),'s')
    for kind in kinds:
        diffs={}
        for rep in range(reps):
            P={}; S={}; idx=[]; ep={}
            for tr,va,te in splits(kind,d,rep):
                idx.append(te); al=np.r_[tr,va]
                for k,dr in NETS:
                    n=k+('_drop' if dr else ''); o=[fit(k,dr,D,t,tr,va,te,sd) for sd in range(seeds)]; S.setdefault(n,[]).append(np.stack([a for a,_ in o])); ep.setdefault(n,[]).extend(e for _,e in o)
                for n,Z in (('LGBM_broad',X['A_broad']),('LGBM_knowledge',XK),('LGBM_evidence',XE)): P.setdefault(n,[]).append(lgbm(Z,y,al,te))
            idx=np.concatenate(idx); Y=y[idx]; P={n:np.concatenate(v) for n,v in P.items()}; S={n:np.concatenate(v,1) for n,v in S.items()}
            for n,v in S.items(): P[n]=v.mean(0)
            P['c2t_drop+LGBM']=.5*P['c2t_drop']+.5*P['LGBM_evidence']; P['concat_drop+LGBM']=.5*P['concat_drop']+.5*P['LGBM_evidence']
            for n,p in P.items(): say(kind,'rep',rep,f'{n:18s} AUC {auc(Y,p):.4f} weighted {auc(Y,p,sample_weight=w[idx]):.4f} AP {ap(Y,p):.4f} Brier {brier(Y,p):.4f} ECE {ece(Y,p):.4f}',('seeds '+' '.join(f'{auc(Y,q):.4f}' for q in S[n])+f' epoch {np.mean(ep[n]):.1f}') if n in S else '')
            g=d.N2DGRMED.values[idx] if kind=='field' else d.N3OCPR.values[idx]
            for a,b in (('c2t_drop','concat_drop'),('c2t','concat'),('concat_drop','concat'),('c2t_drop','nocross_drop'),('c2t_drop','wrongtask_drop'),('c2t_drop','LGBM_broad'),('c2t_drop','LGBM_evidence'),('c2t_drop','LGBM_knowledge'),('c2t_drop+LGBM','concat_drop+LGBM')): say(kind,'rep',rep,'DIFF',a,'-',b,boot(Y,P[a],P[b],g,B=200))
            np.savez_compressed(f'pred_{kind}_{rep}.npz',idx=idx,y=Y,**{n.replace('+','_'):p.astype('float32') for n,p in P.items()})

ENC='sentence-transformers/all-mpnet-base-v2'
# Final CPU analysis without new participants. ENC is set by the wrapper. Outcomes, groups and models fixed before results.
def st():
    subprocess.run([sys.executable,'-m','pip','install','-q','sentence-transformers','statsmodels'],check=False)
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(ENC)
import statsmodels.api as sm
out={}
def rec(k,v): out[k]=v; say(k,v); json.dump(out,open('results.json','w'),indent=1,default=float)
def ci(f,g,B=300,seed=0):
    r=np.random.default_rng(seed); u,inv=np.unique(g,return_inverse=True); ix=[np.where(inv==i)[0] for i in range(len(u))]; v=[f(np.concatenate([ix[k] for k in r.integers(0,len(u),len(u))])) for _ in range(B)]; v=[x for x in v if np.isfinite(x)]
    return [round(float(f(np.arange(len(g)))),4),round(float(np.percentile(v,2.5)),4),round(float(np.percentile(v,97.5)),4)]
raw,lab=nscg(2023); d=prep(raw); t=evidence(lab); y=d.y3.values; X,fi,oi=build(d,t,'T2'); F,O,w=d.N2DGRMED.values,d.N3OCPR.values,d.w.values
R=np.stack([[ (t['CS'][f]@t['TS'][o].T).max(0).mean() for o in range(len(t['TS']))] for f in range(len(t['CS']))])
S={'course_task':(t['cur'][fi]*t['job'][oi]).sum(1),'course_task_best':R[fi,oi],'names':(t['ef'][fi]*t['eo'][oi]).sum(1),'knowledge':t['kn'][fi,oi]}
rec('sample',dict(encoder=ENC,n=len(d),rate=y.mean(),weighted=np.average(y,weights=w),labels={k:lab.get(k) for k in ('RACETHM','HCAPIN','SEX_2023')}))
# RQ1: agreement with reported match, overall and inside a field or a job
for k,s in S.items():
    r={'auc':ci(lambda i:auc(y[i],-s[i]),F),'weighted':round(auc(y,-s,sample_weight=w),4),'mean_by_match':[round(s[d.OCEDRLP.values==c].mean()/1,4) for c in '123'],'sd':round(s.std(),4)}
    for n,g in (('within_field',F),('within_job',O)):
        a=[(auc(y[g==c],-s[g==c]),(g==c).sum()) for c in np.unique(g) if min(y[g==c].sum(),(1-y[g==c]).sum())>=20 and s[g==c].std()>0]
        r[n]=[len(a),round(np.average([x for x,_ in a],weights=[m for _,m in a]),4),round(np.mean([x>.5 for x,_ in a]),3)] if a else None
    rec('rq1_'+k,r)
# RQ1b: other outcomes, field and job fixed effects, standard errors clustered by field
num=lambda c:pd.to_numeric(d[c],errors='coerce'); D=pd.get_dummies(d[['N2DGRMED','N3OCPR','DGRDG','SEX','RACETHM','CTZN','HCAPIN','EDDAD']],drop_first=True).astype('float32'); D['s1']=num('since'); D['s2']=D.s1**2/100; D['a']=num('age_at')
sal,hrs=num('SALARY'),num('HRSWK'); sat=num('JOBSATIS')
def ols(name,Y,ok,extra=None):
    for k in ('course_task','names','knowledge'):
        z=(S[k]-S[k].mean())/S[k].std(); Z=D.copy(); Z.insert(0,'z',z)
        if extra is not None: Z['x']=extra
        m=ok&Z.notna().all(axis=1).values&np.isfinite(Y); A=Z[m]; A=A.loc[:,A.std()>0]; q=sm.OLS(Y[m],sm.add_constant(A)).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(F[m])[0]}); c=q.conf_int().loc['z']
        rec(name+'_'+k,dict(n=int(m.sum()),per_sd=round(q.params['z'],4),ci=[round(c[0],4),round(c[1],4)],p=float(q.pvalues['z'])))
ft=(sal.between(10000,2000000)&hrs.between(35,100)).values; ols('logpay_fulltime',np.log(sal.clip(lower=1)).values,ft,np.log(hrs.clip(lower=1)).values); ols('satisfied',(sat<=2).astype(float).values,sat.between(1,4).values); ols('mismatch',y.astype(float),np.ones(len(d),bool))
rea=d.NRREA.values; u=np.isin(rea,list('1234567')); rec('reason_similarity_z',{c:[int((rea==c).sum()),round(float(((S['course_task']-S['course_task'].mean())/S['course_task'].std())[rea==c].mean()),3)] for c in '1234567'})
# RQ2: three content conditions, repeated group splits
XS={'none':X['A_broad'],'knowledge':X['A_broad'].assign(kn=S['knowledge']),'names':X['C_titles'].drop(columns=['N2DGRMED','N3OCPR']),'content':X['D_evidence'].drop(columns=['N2DGRMED','N3OCPR']).assign(kn=S['knowledge'],best=S['course_task_best']),'content_codes':X['D_evidence'].assign(kn=S['knowledge'],best=S['course_task_best'])}
PROT=['SEX','RACETHM','HCAPIN','CTZN','BTHUS']; XS['content_noprot']=XS['content'].drop(columns=PROT); keep={}
for kind,g in (('field',F),('job',O)):
    A={n:[] for n in XS}
    for rep in range(3):
        u_=np.unique(g); np.random.default_rng(500+rep).shuffle(u_); P={n:np.zeros(len(d)) for n in XS}
        for part in np.array_split(u_,5):
            te=np.isin(g,part); tr,ts=np.where(~te)[0],np.where(te)[0]
            for n,Z in XS.items(): P[n][ts]=lgbm(Z,y,tr,ts,seed=rep)
        for n in XS: A[n].append(P[n])
        rec(f'rq2_{kind}_rep{rep}',{n:[round(auc(y,p),4),round(auc(y,p,sample_weight=w),4),round(ap(y,p),4),round(brier(y,p),4),round(ece(y,p),4)] for n,p in P.items()})
    M={n:np.mean(v,0) for n,v in A.items()}; keep[kind]=M
    for a,b in (('content','none'),('content','knowledge'),('content','names'),('content','content_codes'),('content','content_noprot')): rec(f'rq2_{kind}_diff_{a}-{b}',boot(y,M[a],M[b],g))
# RQ4: groups, on unseen-field predictions
def grp(tag,p):
    c=p>=np.quantile(p,.8)
    for v in ('SEX','RACETHM','HCAPIN'):
        z=d[v].values
        for k in np.unique(z):
            i=z==k
            if y[i].sum()<50: continue
            f=F[i]; Y,Q,C=y[i],p[i],c[i]; rec(f'rq4_{tag}_{v}_{k}',dict(n=int(i.sum()),true=round(Y.mean(),4),pred=round(Q.mean(),4),auc=ci(lambda j:auc(Y[j],Q[j]) if 0<Y[j].sum()<len(j) else np.nan,f,B=150),flagged=round(C.mean(),4),recall=ci(lambda j:C[j][Y[j]==1].mean(),f,B=150),false_flag=round(C[Y==0].mean(),4)))
grp('full',keep['field']['content']); grp('noprot',keep['field']['content_noprot'])
# examples: courses that support a job and tasks no course covers
fk,ok=list(t['fk']),list(t['ok']); inv=lambda L,s:next(i for i,k in enumerate(L) if s in (t['F'] if L is fk else t['O'])[k])
for a,b in (('Economics','Financial specialists'),('Computer science','Software developers'),('Biology, general','Registered nurses'),('General psychology','Other mid-level managers')):
    try:
        i,j=inv(fk,a),inv(ok,b); q=t['CS'][i]@t['TS'][j].T; m=q.max(0); T_=np.array(t['ttext'][j],dtype=object); o_=np.argsort(-m); obs=(fi==i)&(oi==j)
        rec(f'example_{a}->{b}',dict(n=int(obs.sum()),mismatch=round(y[obs].mean(),3) if obs.any() else None,covered=[[T_[x][:110],t['ctitle'][i][q[:,x].argmax()],round(float(m[x]),2)] for x in o_[:3]],uncovered=[[T_[x][:110],round(float(m[x]),2)] for x in o_[-3:]]))
    except Exception as e: say('example error',a,b,repr(e))
np.savez_compressed('pred.npz',y=y,**{f'{k}_{n}':p.astype('float32') for k,M in keep.items() for n,p in M.items()}); say('DONE')


versions()
