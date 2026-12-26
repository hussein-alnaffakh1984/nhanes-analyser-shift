# independent recomputation, no shared code: statsmodels, plain data file
import pandas as pd,numpy as np,statsmodels.api as sm
d=pd.read_csv('nhanes_ckd_dataset.csv')
J=dict(glucose=2.41,sodium=.8,potassium=-1.398,chloride=-1.44,bicarbonate=1.74,albumin=-4.42,total_protein=.36,calcium=-2.12,phosphorus=-1.8,uric_acid=2.37,cholesterol=-3.21,triglycerides=13.44,alt=-15.46,ast=-18.03,alp=9.74)
L=dict(glucose=4.31,sodium=.6,potassium=2.69,chloride=-.8,bicarbonate=-7.65,albumin=1.48,total_protein=3.13,calcium=.84,phosphorus=-2.23,uric_acid=-.04,cholesterol=.61,triglycerides=2.22,alt=6.96,ast=.59,alp=9.68)
F=[k+'_si' for k in J]
for nm,dv,vl,S in (('change1',['2011-2012','2013-2014','2015-2016'],'2017-2020',J),('change2',['2017-2020'],'2021-2023',L)):
    for o in ('diabetes_dx','hypertension_dx'):
        a=d[d.cycle.isin(dv)&d[o].notna()];v=d[(d.cycle==vl)&d[o].notna()];med=a[F].median()
        X=lambda q,c:np.column_stack([np.ones(len(q)),(q[c].fillna(med) if c is not A0 else q[c]).values])
        A0=['age','sex_female'];A1=A0+F;mu,sd=a[A1].mean(),a[A1].std()
        Z=lambda q,c:sm.add_constant(((q[c].fillna(med)-mu[c])/sd[c]).values,has_constant='add')
        m1=sm.GLM(a[o].values,Z(a,A1),family=sm.families.Binomial()).fit();m0=sm.GLM(a[o].values,Z(a,A0),family=sm.families.Binomial()).fit()
        obs=(v[o].sum()/m1.predict(Z(v,A1)).sum())/(v[o].sum()/m0.predict(Z(v,A0)).sum())
        s=a.copy()
        for k,p in S.items():s[k+'_si']*=1+p/100
        true=(v[o].sum()/m1.predict(Z(v,A1)).sum())/(a[o].sum()/m1.predict(Z(a,A1)).sum())   # change in O/E of the laboratory model itself (DEVIATIONS.md, item 11)
        print(nm,o,'O/E change %.3f, relative to age-sex model %.3f, simulated %.3f'%(true,obs,m1.predict(Z(a,A1)).sum()/m1.predict(Z(s,A1)).sum()))
print('\nMean change adjusted for age and sex, % vs paired %')
import statsmodels.formula.api as smf
rows=[]
for k in J:
    c=k+'_si';r=dict(analyte=k)
    for nm,p,q,S in (('2017',['2015-2016','2013-2014','2011-2012'],'2017-2020',J),('2021',['2017-2020'],'2021-2023',L)):
        x=d[d.cycle.isin(p+[q])&d[c].notna()].copy();x['new']=(x.cycle==q)*1.;x['yy']=x[c]
        f=smf.ols('yy~new+C(sex_female)*(age+I(age**2))',x).fit();r['pop'+nm]=round(100*f.params['new']/x.yy[x.new==0].mean(),1);r['paired'+nm]=S[k]
    rows.append(r)
r=pd.DataFrame(rows);print(r.to_string());print('corr 2017 %.2f  2021 %.2f'%(r.pop2017.corr(r.paired2017),r.pop2021.corr(r.paired2021)));print('MAD 2017 %.2f 2021 %.2f'%((r.pop2017-r.paired2017).abs().mean(),(r.pop2021-r.paired2021).abs().mean()))
