#include <Alembic/Abc/All.h>
#include <Alembic/AbcCoreOgawa/All.h>
#include <iostream>
#include <fstream>
using namespace Alembic::Abc;

std::string outdir;
void walkProps(ICompoundProperty p, std::string path, int d){
  for(size_t i=0;i<p.getNumProperties();++i){
    const AbcA::PropertyHeader &h=p.getPropertyHeader(i);
    std::string np=path+"/"+h.getName();
    std::cout<<std::string(d*2,' ')<<h.getName()<<" ["<<(h.isCompound()?"C":h.isArray()?"A":"S")<<"] ";
    if(h.isCompound()){ std::cout<<"\n"; walkProps(ICompoundProperty(p,h.getName()),np,d+1); continue;}
    auto dt=h.getDataType(); std::cout<<dt<<" ";
    if(h.isArray()){
      IArrayProperty ap(p,h.getName()); size_t ns=ap.getNumSamples(); std::cout<<"samples="<<ns;
      if(ns){ AbcA::ArraySamplePtr s; ap.get(s, ISampleSelector((index_t)ns-1));
        size_t n=s->getDimensions().numPoints(); std::cout<<" n="<<n;
        std::string fn=outdir+"/"; for(char c: np) fn+= (c=='/'?'_':c); if(fn.size()>240) fn=outdir+"/L_"+fn.substr(fn.size()-200);
        std::ofstream o(fn,std::ios::binary); o.write((const char*)s->getData(), n*dt.getNumBytes()); }
      std::cout<<"\n";
    } else {
      IScalarProperty sp(p,h.getName()); size_t ns=sp.getNumSamples(); std::cout<<"samples="<<ns;
      if(ns){ std::vector<char> buf(dt.getNumBytes()*1); 
        if(dt.getPod()==Alembic::Util::kStringPOD){ std::string sv; sp.get(&sv, ISampleSelector((index_t)ns-1)); std::cout<<" = "<<sv.substr(0,80);}
        else { sp.get(buf.data(), ISampleSelector((index_t)ns-1));
          if(dt.getPod()==Alembic::Util::kFloat64POD){ for(int k=0;k<std::min<int>(dt.getExtent(),16);k++) std::cout<<" "<<((double*)buf.data())[k]; }
          else if(dt.getPod()==Alembic::Util::kFloat32POD){ for(int k=0;k<std::min<int>(dt.getExtent(),16);k++) std::cout<<" "<<((float*)buf.data())[k]; }
          else if(dt.getPod()==Alembic::Util::kUint32POD){ for(int k=0;k<std::min<int>(dt.getExtent(),16);k++) std::cout<<" "<<((uint32_t*)buf.data())[k]; }
        }}
      std::cout<<"\n";
    }
  }
}
int cnt=0;
void walk(IObject o,int d){
  cnt++; bool verbose = true || o.getName().find("mvgCloud")!=std::string::npos || o.getName().find("PointCloud")!=std::string::npos;
  if(verbose) std::cout<<std::string(d*2,' ')<<"OBJ "<<o.getFullName()<<" schema="<<o.getMetaData().get("schema")<<"\n";
  if(verbose) walkProps(o.getProperties(), o.getFullName(), d+1);
  for(size_t i=0;i<o.getNumChildren();++i) walk(o.getChild(i),d+1);
}
int main(int argc,char**argv){ outdir=argv[2]; IArchive a(Alembic::AbcCoreOgawa::ReadArchive(),argv[1]); walk(a.getTop(),0); std::cout<<"objects="<<cnt<<"\n";}
