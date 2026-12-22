/* Semi-global (free end gaps) pairwise alignment, linear gap; identity = identical columns / min(len). */
#include <stdlib.h>
#include <string.h>
#define MATCH 2
#define MISM (-1)
#define GAP (-2)
static double ident(const char*a,int la,const char*b,int lb,int*s,int*m,int*s2,int*m2){
  for(int j=0;j<=lb;j++){s[j]=0;m[j]=0;}
  for(int i=1;i<=la;i++){
    s2[0]=0;m2[0]=0;
    for(int j=1;j<=lb;j++){
      int eq=a[i-1]==b[j-1];
      int d=s[j-1]+(eq?MATCH:MISM), dm=m[j-1]+eq;
      int u=s[j]+GAP, um=m[j];
      int l=s2[j-1]+GAP, lm=m2[j-1];
      int best=d,bm=dm;
      if(u>best){best=u;bm=um;}
      if(l>best){best=l;bm=lm;}
      s2[j]=best;m2[j]=bm;
    }
    int*t=s;s=s2;s2=t;t=m;m=m2;m2=t;
  }
  /* free end gaps: best over last row and last column; approximate with last row max (row i=la held in s) */
  int bs=-(1<<30),bm=0;
  for(int j=0;j<=lb;j++) if(s[j]>bs){bs=s[j];bm=m[j];}
  int mn=la<lb?la:lb;
  return (double)bm/mn;
}
void allpairs(const char*cat,const int*off,const int*len,int n,double*out){
  int mx=0;for(int i=0;i<n;i++)if(len[i]>mx)mx=len[i];
  int*b=malloc(4*sizeof(int)*(mx+1));
  int*s=b,*m=b+mx+1,*s2=b+2*(mx+1),*m2=b+3*(mx+1);
  for(int i=0;i<n;i++){out[i*n+i]=1.0;
    for(int j=i+1;j<n;j++){double v=ident(cat+off[i],len[i],cat+off[j],len[j],s,m,s2,m2),w=ident(cat+off[j],len[j],cat+off[i],len[i],s,m,s2,m2);if(w>v)v=w;out[i*n+j]=out[j*n+i]=v;}}
  free(b);
}
