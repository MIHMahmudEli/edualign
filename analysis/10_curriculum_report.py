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
    return d,{c:lab(c) for c in ('N2DGRMED','N3OCPR','N2BAMED','HDRGN')}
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
    nus=courses()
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

ENC='sentence-transformers/all-MiniLM-L6-v2'; SRC='nus'; import glob,hashlib,csv; CACHE={}
class Enc:
    def __init__(s): s.m={}
    def encode(s,x,batch_size=64,**k):
        x=list(x); h=ENC+hashlib.md5('\x00'.join(x).encode()).hexdigest()
        if h not in CACHE:
            if ENC not in s.m:
                subprocess.run([sys.executable,'-m','pip','install','-q','sentence-transformers','statsmodels'],check=False)
                from sentence_transformers import SentenceTransformer; s.m[ENC]=SentenceTransformer(ENC)
            CACHE[h]=s.m[ENC].encode(x,batch_size=batch_size)
        return CACHE[h]
_E=Enc()
def st(): return _E
def courses():
    H='https://huggingface.co/datasets/'; U={'usc':(H+'USC/USC-Course-Catalog/resolve/6437a276745acf9f9c58bae06e982edec81facde/course_data.csv','Class Name','Catalogue'),'mit':(H+'chaseharmon/MIT_Course_Catalog/resolve/5acd03f47029af9f758a1edab376a7e3e76055e6/train.csv','Name','Description')}
    if SRC=='nus':
        n=json.load(open(get('https://api.nusmods.com/v2/2025-2026/moduleInfo.json','nus.json'),encoding='utf-8')); return uniq([x for x in n if len(x.get('description') or '')>100 and x.get('semesterData')])
    u,a,b=U[SRC]; d=pd.read_csv(get(u,SRC+'.csv'),dtype=str,keep_default_na=False); o={}
    for t,x in zip(d[a].str.strip(),d[b].str.strip()):
        if len(x)>100: o.setdefault((t,x),{'title':t,'description':x})
    return list(o.values())
out={}
def rec(k,v): out[k]=v; say(k,v); json.dump(out,open('results.json','w'),indent=1,default=float)
def met(y,p,w): return [round(auc(y,p),4),round(auc(y,p,sample_weight=w),4),round(ap(y,p),4),round(brier(y,p),4),round(ece(y,p),4)]
def ci(f,g,B=300,seed=0):
    r=np.random.default_rng(seed); u,inv=np.unique(g,return_inverse=True); ix=[np.where(inv==i)[0] for i in range(len(u))]; v=[f(np.concatenate([ix[k] for k in r.integers(0,len(u),len(u))])) for _ in range(B)]; v=[x for x in v if np.isfinite(x)]
    return [round(float(f(np.arange(len(g)))),4),round(float(np.percentile(v,2.5)),4),round(float(np.percentile(v,97.5)),4)]
def gf(g,k,r): u=np.unique(g); r.shuffle(u); return [np.isin(g,x) for x in np.array_split(u,k)]
def best(t): return np.stack([[(t['CS'][f]@t['TS'][o].T).max(0).mean() for o in range(len(t['TS']))] for f in range(len(t['CS']))])
def feats(d,t):
    X,fi,oi=build(d,t,'T2'); dr=lambda Z:Z.drop(columns=['N2DGRMED','N3OCPR']); R=best(t)
    return dict(none=X['A_broad'],names=dr(X['C_titles']),content=dr(X['D_evidence']).assign(kn=t['kn'][fi,oi],best=R[fi,oi])),fi,oi,R

# Curriculum report. Coverage of a task by a field = similarity to its closest course, as a percentile among all 137 fields.
# Fixed before results: (1) coverage must agree with independent US syllabi (Atlas) better than shuffled fields; (2) lists must agree between catalogues;
# (3) field coverage computed from 2021 employment must relate to mismatch among people who entered in 2023. All results are reported, whichever way they fall.
from scipy.stats import spearmanr,rankdata
d,lab=nscg(2023); d=prep(d); a,_=nscg(2021); a=prep(a); b=d[d.COHORT=='K']; fk=list(lab['N2DGRMED']); ok=list(lab['N3OCPR'])
sh=a.pivot_table(index='N2DGRMED',columns='N3OCPR',values='w',aggfunc='sum',fill_value=0).reindex(index=fk,columns=ok).fillna(0).values; n21=a.N2DGRMED.value_counts().reindex(fk).fillna(0).values; sh=sh/sh.sum(1,keepdims=True).clip(1e-9)
g=b.groupby('N2DGRMED'); nt=g.size().reindex(fk).fillna(0).values; mm=g.apply(lambda q:np.average(q.y3,weights=q.w)).reindex(fk).values; use=(nt>=50)&(n21>=50); grp=b.groupby('N2DGRMED').NDGMEMG.first().reindex(fk).values
atl=glob.glob('**/atlas_field_dwa.csv.gz',recursive=True); say('atlas file',atl); AT=pd.read_csv(atl[0],index_col=0); V=AT.values; R0=V/V.sum(1,keepdims=True); LR=np.log((R0/R0.mean(0).clip(1e-9)).clip(1e-3)); COV={}
for ENC in ('sentence-transformers/all-MiniLM-L6-v2','sentence-transformers/all-mpnet-base-v2'):
  for SRC in ('nus','usc','mit'):
    t=evidence(lab); key=(ENC.split('/')[1][:9],SRC); q=np.einsum('fid,ojd->foij',t['CS'],t['TS'],optimize=True).max(2) if False else np.stack([np.stack([(t['CS'][f]@t['TS'][o].T).max(0) for o in range(len(ok))]) for f in range(len(fk))]); pc=(rankdata(q,axis=0)-1)/(len(fk)-1); COV[key]=pc
    fc=(sh[:,:,None]*pc).sum(1).mean(1); nm=t['ef']@t['eo'].T; fn=(sh*((rankdata(nm,axis=0)-1)/(len(fk)-1))).sum(1); i=np.where(use)[0]; r=np.random.default_rng(0)
    def cb(x,z): B=[spearmanr(x[j],z[j])[0] for j in (r.choice(i,len(i)) for _ in range(1000))]; return [round(spearmanr(x[i],z[i])[0],3)]+[round(float(v),3) for v in np.percentile(B,[2.5,97.5])]
    res=lambda x:x-pd.Series(np.where(use,x,np.nan)).groupby(pd.Series(grp)).transform('mean').values
    rec('coverage_mismatch_%s_%s'%key,dict(fields=len(i),people=int(nt[i].sum()),spearman=cb(fc,mm),within_broad_field=cb(res(fc),res(mm)),names=cb(fn,mm)))
    z=zipfile.ZipFile('onet.zip'); rd=lambda f:pd.read_csv(z.open(f'db_30_0_text/{f}.txt'),sep='\t'); td=rd('Tasks to DWAs'); ts=rd('Task Statements'); rf=rd('DWA Reference').set_index('DWA ID')['DWA Title']; ci_={c.strip():k for k,c in enumerate(AT.columns)}; td['i']=td['DWA ID'].map(rf).str.strip().map(ci_); m=td.dropna(subset=['i']).merge(ts[['Task ID','Task']].drop_duplicates('Task ID'),on='Task ID') if 'Task' not in td else td.dropna(subset=['i']); T2D=m.groupby('Task').i.apply(lambda v:sorted({int(x) for x in v})).to_dict()
    s=t['ef']@nn_(st().encode(list(AT.index))).T; fm=s.argmax(1); sim=s.max(1); U={}
    for o in range(len(ok)):
        for j,x in enumerate(t['ttext'][o]):
            if x in T2D: U.setdefault(x,(o,j))
    ks=list(U); Q=np.stack([pc[:,U[x][0],U[x][1]] for x in ks],1); L=np.stack([LR[:,T2D[x]].mean(1) for x in ks],1); L=(rankdata(L,axis=0)-1)/(len(L)-1); ff=np.where(sim>=.5)[0]; cc=np.corrcoef(rankdata(Q[ff],axis=1),rankdata(L,axis=1))[:len(ff),len(ff):]; own=cc[np.arange(len(ff)),fm[ff]]
    nul=[np.mean(cc[np.arange(len(ff)),r.permutation(fm[ff])]) for _ in range(1000)]; rec('atlas_check_%s_%s'%key,dict(tasks=len(ks),fields=len(ff),mean_rho=round(float(own.mean()),3),ci=[round(float(np.mean(r.choice(own,len(own)))),3) for _ in range(0)]+[round(float(v),3) for v in np.percentile([np.mean(r.choice(own,len(own))) for _ in range(1000)],[2.5,97.5])],shuffled=[round(float(np.mean(nul)),3),round(float(np.percentile(nul,97.5)),3)],share_positive=round(float((own>0).mean()),3),own_field_rank=round(float(np.mean([(cc[k]<own[k]).mean() for k in range(len(ff))])),3)))
    if key[0].startswith('all-MiniL'):
        rows=[]
        for f in range(len(fk)):
            for o in np.argsort(-sh[f])[:5]:
                if sh[f,o]<=0: continue
                seen=set(); od=[j for j in np.argsort(-pc[f,o]) if not (t['ttext'][o][j] in seen or seen.add(t['ttext'][o][j]))]; C=t['CS'][f]@t['TS'][o].T
                for tag,js in (('covered',od[:4]),('not covered',od[-4:])):
                    for j in js: rows.append([t['F'][fk[f]],t['O'][ok[o]],round(sh[f,o],3),tag,t['ttext'][o][j],round(pc[f,o,j],2),t['ctitle'][f][C[:,j].argmax()] if tag=='covered' else ''])
        pd.DataFrame(rows,columns=['field','occupation','share_of_graduates','status','task','percentile','closest_course']).to_csv(f'curriculum_report_{SRC}.csv',index=False)
wt=sh/sh.sum(1,keepdims=True).clip(1e-9); top=np.argsort(-sh,1)[:,:5]; ks=list(COV)
for x,z_ in itertools.combinations(ks,2):
    v=[spearmanr(COV[x][f,top[f]].ravel(),COV[z_][f,top[f]].ravel())[0] for f in range(len(fk))]; low=[len(set(np.argsort(COV[x][f,top[f]].ravel())[:20])&set(np.argsort(COV[z_][f,top[f]].ravel())[:20]))/20 for f in range(len(fk))]; rec(f'agreement_{x}_{z_}',dict(mean_rho=round(float(np.nanmean(v)),3),p10=round(float(np.nanpercentile(v,10)),3),same_lowest20=round(float(np.mean(low)),3),chance=round(20/160,3)))
say('DONE')


versions()
