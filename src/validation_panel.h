#pragma once
#include <future>
#include <chrono>
#include <map>
#include <sstream>
#include <process.h>
struct ValidationPanel {
    std::future<int> job;
    std::filesystem::path exe, folder="results/v07_full";
    std::string status="Load existing results or run validation.";
    std::vector<std::vector<std::string>> bench, orbit, science;
    bool busy=false;
    explicit ValidationPanel(const char* argv0):exe(std::filesystem::absolute(argv0).parent_path()/"galaxy_validate.exe") { load(); }
    static std::vector<std::vector<std::string>> read(const std::filesystem::path& p,size_t cols){
        std::ifstream f(p); std::string line,cell; std::getline(f,line); std::vector<std::vector<std::string>> rows;
        while(std::getline(f,line)){std::istringstream s(line);std::vector<std::string> r;while(std::getline(s,cell,','))r.push_back(cell);if(r.size()==cols)rows.push_back(r);}return rows;
    }
    void load(){bench=read(folder/"benchmark.csv",9);orbit=read(folder/"orbit.csv",7);science=read(folder/"science.csv",11);}
    void poll(){if(busy && job.wait_for(std::chrono::seconds(0))==std::future_status::ready){try{int rc=job.get();status=rc==0?"Completed; inspect numerical errors.":"Validation failed; inspect terminal.";}catch(const std::exception& e){status=e.what();}busy=false;load();}}
    void launch(const char* mode){try{auto base=std::filesystem::path("results")/("v10_"+std::to_string(std::time(nullptr)));folder=base;for(int i=1;std::filesystem::exists(folder);++i)folder=base.string()+"_"+std::to_string(i);std::filesystem::create_directories(folder);auto e=exe.string(),d=std::filesystem::absolute(folder).string(),m=std::string(mode);job=std::async(std::launch::async,[e,d,m](){auto arg0="\""+e+"\"", arg3="\""+d+"\"";return int(_spawnl(_P_WAIT,e.c_str(),arg0.c_str(),m.c_str(),"10000",arg3.c_str(),(char*)nullptr));});busy=true;status="Running in background; live physics paused.";}catch(const std::exception& e){status=e.what();}}
    void draw(bool& paused){
        ImGui::TextWrapped("Fixed seeded 10,000-particle validation; independent of live scenario.");
        ImGui::BeginDisabled(busy);
        for(const char* m:{"orbit","benchmark","science","all"}){if(ImGui::Button(m)){paused=true;launch(m);}if(std::string(m)!="all")ImGui::SameLine();}
        if(ImGui::Button("Load v0.7 results")){folder="results/v07_full";load();status="Loaded existing CSV rows.";}
        ImGui::SameLine();if(ImGui::Button("Refresh"))load();
        ImGui::EndDisabled();ImGui::TextWrapped("%s",status.c_str());ImGui::TextWrapped("%s",folder.string().c_str());
        if(busy)return;
        try{
            std::map<std::string,std::vector<double>> groups;double pe=0,ve=0;
            for(auto& r:bench){groups[r[1]+" / "+r[2]].push_back(std::stod(r[5]));pe=std::max(pe,std::stod(r[7]));ve=std::max(ve,std::stod(r[8]));}
            ImGui::SeparatorText("Benchmark medians (ms/step)");double cpu=0,gpu=1e99;std::string best;
            for(auto& g:groups){auto& v=g.second;std::sort(v.begin(),v.end());double med=(v[(v.size()-1)/2]+v[v.size()/2])/2;ImGui::Text("%s: %.5f (%zu)",g.first.c_str(),med,v.size());if(g.first=="openmp / 24")cpu=med;if(g.first.find("openmp")!=0&&med<gpu){gpu=med;best=g.first;}}
            if(cpu>0&&gpu<1e99)ImGui::Text("24-thread speedup: %.2fx (%s)",cpu/gpu,best.c_str());
            if(!bench.empty())ImGui::Text("Max position / velocity: %.3g / %.3g",pe,ve);
            ImGui::SeparatorText("Science: endpoint / sampled peak (%)");std::map<std::string,std::vector<float>> hist;
            for(auto& r:science)hist[r[0]+" / "+r[1]].push_back(std::stof(r[7]));
            for(auto& g:hist){float peak=0;for(float x:g.second)peak=std::max(peak,std::abs(x));ImGui::Text("%s: %+.5g / %.5g",g.first.c_str(),g.second.back(),peak);ImGui::PlotLines(("##"+g.first).c_str(),g.second.data(),int(g.second.size()),0,nullptr,FLT_MAX,FLT_MAX,ImVec2(-1,45));}
            ImGui::SeparatorText("Orbit endpoint errors (position / velocity)");for(auto& r:orbit)ImGui::Text("%s %s: %.3g / %.3g",r[0].c_str(),r[1].c_str(),std::stod(r[4]),std::stod(r[5]));
        }catch(const std::exception& e){ImGui::TextWrapped("CSV parse error: %s",e.what());}
    }
};
