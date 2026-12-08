/* ═══ NNU旅行社 - Alpine.js App ═══ */

function app() {
  return {
    page: 'home',
    pages: [
      { key: 'home', label: '首页' },
      { key: 'survey', label: '偏好' },
      { key: 'chat', label: '推荐' },
      { key: 'explain', label: '解读' },
      { key: 'explore', label: '探索' },
    ],

    // Survey steps
    surveyStep: 0,
    surveySteps: ['基本信息', '价值观', '出行行为', '出游动机', '线路偏好'],

    // Chat
    messages: [],
    chatInput: '',
    chatLoading: false,
    currentRoute: null,
    currentExplanation: null,
    constraints: {},

    // 约束引导流程
    guideDone: false,
    guideStep: 0,
    guideLabels: ['选择城市','景点数量','总预算','时间预算','旅游类型','旅行风格'],
    guide: {
      cities: [],
      maxPois: '',
      budget: '',
      duration: '',
      companion: '',
      style: '',
    },
    allGuideCities: ['南京','苏州','无锡','常州','镇江','扬州','泰州','南通','盐城','连云港','徐州','宿迁','淮安'],
    toggleGuideCity(c){
      const i=this.guide.cities.indexOf(c);
      i>=0?this.guide.cities.splice(i,1):this.guide.cities.push(c);
    },
    guideNext(){
      if(this.guideStep<5){this.guideStep++;}
      else{this.finishGuide();}
    },
    guidePrev(){if(this.guideStep>0)this.guideStep--;},
    guideSkipAll(){this.finishGuide();},
    finishGuide(){
      this.guideDone=true;
      // 更新约束显示
      this.constraints={};
      if(this.guide.cities.length) this.constraints.city=this.guide.cities.join('、');
      if(this.guide.maxPois) this.constraints.max_pois=this.guide.maxPois;
      if(this.guide.budget) this.constraints.budget=this.guide.budget;
      if(this.guide.duration) this.constraints.duration=this.guide.duration;
      if(this.guide.companion) this.constraints.companion=this.guide.companion;
      if(this.guide.style) this.constraints.style=this.guide.style;
      // 显示欢迎语，等待用户输入
      this.messages.push({role:'assistant',content:'已记录您的偏好，请在下方输入您的具体需求开始推荐。\n\n比如：「帮我规划一条路线」「想看历史文化景点」「轻松一点的路线」'});
    },

    // Survey — 与原始问卷完全一致的58维结构
    surveyDone: false,
    survey: {
      // A部分：基本信息
      gender: '男', age: '25岁及以下', edu: '本科',
      income: '5001–8000元', occupation: '学生',
      life_stage: '未婚',
      // B部分：个人价值观（1-5）
      sva_respect: 3, sva_warm_relation: 3, sva_enjoyment: 3, sva_security: 3,
      sva_belonging: 3, sva_achievement: 3, sva_excitement: 3, sva_autonomy: 3,
      sva_convenience: 3, sva_privacy: 3,
      // C部分：出行情况
      cities_visited: '', route_pois: '',
      duration: '2天1晚', companion: '独自',
      most_visited_city: '', city_visit_count: '1次',
      total_spend: '500元及以下',
      // D1部分：出游动机（1-5）
      mot_relax: 3, mot_novelty: 3, mot_culture: 3,
      mot_bonding: 3, mot_photo: 3, mot_nature: 3,
      // D2部分：线路偏好（1-5）
      pref_culture: 3, pref_scenery: 3, pref_food: 3,
      pref_transport: 3, pref_cost: 3, pref_not_crowded: 3,
      // 数据授权
      consent_train: false,
    },
    svaItems: [
      { label: '受到尊重', key: 'sva_respect' },
      { label: '与他人关系', key: 'sva_warm_relation' },
      { label: '生活的乐趣与享受', key: 'sva_enjoyment' },
      { label: '安全感', key: 'sva_security' },
      { label: '归属感', key: 'sva_belonging' },
      { label: '成就感', key: 'sva_achievement' },
      { label: '兴奋与刺激', key: 'sva_excitement' },
      { label: '自主性', key: 'sva_autonomy' },
      { label: '便利性', key: 'sva_convenience' },
      { label: '隐私性', key: 'sva_privacy' },
    ],
    motItems: [
      { label: '想放松一下、缓解压力', key: 'mot_relax' },
      { label: '想找点新鲜感（体验没做过的）', key: 'mot_novelty' },
      { label: '想看看历史文化、长见识', key: 'mot_culture' },
      { label: '想和同伴一起玩、增进感情', key: 'mot_bonding' },
      { label: '想打卡拍照、分享给别人看', key: 'mot_photo' },
      { label: '想亲近自然、看看风景', key: 'mot_nature' },
    ],
    prefItems: [
      { label: '人文/文化看点多', key: 'pref_culture' },
      { label: '风景好、自然环境舒服', key: 'pref_scenery' },
      { label: '好吃的多、当地特色强', key: 'pref_food' },
      { label: '交通方便、走起来省事', key: 'pref_transport' },
      { label: '整体花费比较划算', key: 'pref_cost' },
      { label: '人不太挤、体验更舒服', key: 'pref_not_crowded' },
    ],

    // Survey C — 城市选择 + 景点搜索
    allCities: ['南京','苏州','无锡','常州','镇江','扬州','泰州','南通','盐城','连云港','徐州','宿迁','淮安'],
    selectedCities: [],
    poiSearch: '',
    poiResults: [],
    selectedPois: [],
    customPoi: '',
    customWarning: false,
    toggleCity(c){ const i=this.selectedCities.indexOf(c); if(i>=0){this.selectedCities.splice(i,1);}else{this.selectedCities.push(c);} this.survey.cities_visited=this.selectedCities.join('、'); },
    async doPoiSearch(){
      const kw=this.poiSearch.trim();
      if(kw.length<1){this.poiResults=[];return;}
      try{
        const r=await fetch('/api/pois?search='+encodeURIComponent(kw));
        if(r.ok){this.poiResults=(await r.json()).slice(0,15);}else{this.poiResults=[];}
      }catch(e){this.poiResults=[];}
    },
    pickPoi(name){ if(!this.selectedPois.includes(name)){this.selectedPois.push(name);} this.poiSearch='';this.poiResults=[]; this.survey.route_pois=this.selectedPois.join('、'); },
    removePoi(i){ this.selectedPois.splice(i,1); this.survey.route_pois=this.selectedPois.join('、'); },
    addCustomPoi(){ const v=this.customPoi.trim(); if(v){this.selectedPois.push(v);this.customPoi='';this.customWarning=false;this.survey.route_pois=this.selectedPois.join('、');} },
    canNextFromC(){ if(this.customPoi.trim()){this.customWarning=true;return false;} this.customWarning=false;return true; },

    // POI Explorer
    poiList: [],
    poiCities: [],
    poiFilter: { city: '', culture: '', grade: '' },
    poiPageNum: 1,
    poiPageSize: 12,
    poiTotalPages: 1,
    poiPage: [],
    poiMap: null,

    // Route map
    routeMap: null,

    // ── Init ──
    init() {
      this.loadPoiCities();
      this.loadPois();
      // Watch page changes — sync gooey nav
      this.$watch('page', (val) => {
        if(window._gooeyNavSync) window._gooeyNavSync(val);
        if (val === 'explore') {
          this.$nextTick(() => {
            const det = document.querySelector('section[x-show*="explore"] details');
            if (det) {
              det.addEventListener('toggle', () => {
                if (det.open) setTimeout(() => this.renderPoiMap(), 100);
              }, { once: true });
            }
          });
        }
        if (val === 'explain' && this.currentExplanation) {
          this.$nextTick(() => this.loadHeatmap());
        }
        if (val === 'chat' && this.currentRoute) {
          this.$nextTick(() => this.renderRouteMap());
        }
      });
    },

    // ── Chat ──
    chatThinking: '',
    chatLoadingStep: 1,
    _loadingTimer: null,
    async sendChat(msg) {
      if (!msg || !msg.trim() || this.chatLoading) return;
      // 自动附加约束信息
      let fullMsg = msg.trim();
      if (this.guideDone && Object.keys(this.constraints).length) {
        const parts = [];
        if (this.constraints.city) parts.push(this.constraints.city);
        if (this.constraints.max_pois) parts.push(this.constraints.max_pois + '个景点');
        if (this.constraints.budget) parts.push('预算' + this.constraints.budget);
        if (this.constraints.duration) parts.push(this.constraints.duration);
        if (this.constraints.companion) parts.push(this.constraints.companion);
        if (this.constraints.style) parts.push('偏好' + this.constraints.style);
        if (parts.length && !this.currentRoute) {
          fullMsg = fullMsg + '，' + parts.join('，');
        }
      }
      this.messages.push({ role: 'user', content: msg });
      this.currentRoute = null;
      this.chatLoading = true;
      this.chatThinking = '';
      this.chatLoadingStep = 1;
      this.scrollChat();
      this._loadingTimer = setInterval(() => {
        if (this.chatLoadingStep < 3) this.chatLoadingStep++;
      }, 2000);
      try {
        const res = await fetch('/api/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ message: fullMsg })
        });
        const data = await res.json();
        // 展示思考过程
        if (data.thinking) {
          this.messages.push({ role: 'thinking', content: data.thinking });
        }
        this.messages.push({ role: 'assistant', content: data.response_text || '抱歉，出了点问题。' });
        if (data.route && data.route.pois && data.route.pois.length) {
          this.currentRoute = data.route;
          this.$nextTick(() => this.renderRouteMap());
        }
        if (data.explanation) {
          this.currentExplanation = data.explanation;
        }
        this.refreshConstraints();
      } catch (e) {
        this.messages.push({ role: 'assistant', content: '网络错误，请稍后重试。' });
      }
      this.chatLoading = false;
      this.chatThinking = '';
      if (this._loadingTimer) { clearInterval(this._loadingTimer); this._loadingTimer = null; }
      this.scrollChat();
    },

    async refreshConstraints() {
      try {
        const res = await fetch('/api/status');
        const data = await res.json();
        this.constraints = data.parsed_request || {};
      } catch (e) {}
    },

    scrollChat() {
      this.$nextTick(() => {
        const el = document.getElementById('chatMessages');
        if (el) el.scrollTop = el.scrollHeight;
      });
    },

    quickScenario(msg) {
      this.page = 'chat';
      this.$nextTick(() => this.sendChat(msg));
    },

    // ── Survey ──
    async submitSurvey() {
      const s = this.survey;
      const genderMap = { '男': 'male', '女': 'female' };
      const ageMap = { '25岁以下': 'le25', '26-34岁': '26_34', '35-44岁': '35_44', '45-54岁': '45_54', '55岁以上': 'ge55' };
      const durMap = { '半天-1天': 'half_day_1d', '2天1夜': '2d1n', '3天2夜': '3d2n', '4天以上': 'ge4d' };
      const compMap = { '独自': 'solo', '伴侣': 'couple', '家庭（含儿童）': 'family_with_kids', '家庭（不含儿童）': 'family_no_kids', '朋友/同学': 'friends', '同事': 'colleagues' };

      const profile = {
        A1_gender: genderMap[s.gender] || 'male',
        A2_age: ageMap[s.age] || '26_34',
        B3_duration: durMap[s.duration] || '2d1n',
        B4_companion: compMap[s.companion] || 'solo',
        C1_respect: s.sva_respect, C1_warm_relation: s.sva_warm_relation,
        C1_enjoyment: s.sva_enjoyment, C1_security: s.sva_security,
        C1_belonging: s.sva_belonging, C1_achievement: s.sva_achievement,
        C1_excitement: s.sva_excitement, C1_autonomy: s.sva_autonomy,
        C1_convenience: s.sva_convenience, C1_privacy: s.sva_privacy,
        D1_relax: s.mot_relax, D1_novelty: s.mot_novelty,
        D1_culture_learning: s.mot_culture, D1_bonding: s.mot_bonding,
        D1_photo_share: s.mot_photo, D1_nature: s.mot_nature,
        D2_culture_sights: s.pref_culture, D2_nature_scenery: s.pref_scenery,
        D2_food_local: s.pref_food, D2_transport_convenient: s.pref_transport,
        D2_cost_effective: s.pref_cost, D2_not_crowded: s.pref_not_crowded,
      };
      try {
        await fetch('/api/survey', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ profile })
        });
      } catch (e) {}
      this.surveyDone = true;
    },

    // ── POI Explorer ──
    async loadPoiCities() {
      try {
        const res = await fetch('/api/pois/cities');
        this.poiCities = await res.json();
      } catch (e) {}
    },

    async loadPois() {
      const params = new URLSearchParams();
      if (this.poiFilter.city) params.set('city', this.poiFilter.city);
      if (this.poiFilter.culture) params.set('culture', this.poiFilter.culture);
      if (this.poiFilter.grade) params.set('grade', this.poiFilter.grade);
      try {
        const res = await fetch('/api/pois?' + params.toString());
        this.poiList = await res.json();
      } catch (e) { this.poiList = []; }
      this.poiPageNum = 1;
      this.updatePoiPage();
      this.$nextTick(() => this.renderPoiMap());
    },

    updatePoiPage() {
      this.poiTotalPages = Math.max(1, Math.ceil(this.poiList.length / this.poiPageSize));
      const start = (this.poiPageNum - 1) * this.poiPageSize;
      this.poiPage = this.poiList.slice(start, start + this.poiPageSize);
    },

    // ── Maps ──
    renderRouteMap() {
      const container = document.getElementById('routeMap');
      if (!container || !this.currentRoute) return;
      if (this.routeMap) { this.routeMap.remove(); this.routeMap = null; }

      const pois = this.currentRoute.pois.filter(p => p.lat && p.lon);
      if (!pois.length) return;

      const map = L.map(container, { zoomControl: false });
      L.control.zoom({ position: 'bottomright' }).addTo(map);
      L.tileLayer('https://webrd0{s}.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}', {
        subdomains: '1234', maxZoom: 18, attribution: '&copy; 高德地图'
      }).addTo(map);

      const markers = [];
      pois.forEach((p, i) => {
        const marker = L.marker([p.lat, p.lon], {
          icon: L.divIcon({
            className: '',
            html: `<div style="
              background:linear-gradient(135deg,#64D2FF,#0A84FF);
              color:white;width:30px;height:30px;border-radius:50%;
              display:flex;align-items:center;justify-content:center;
              font-size:13px;font-weight:700;
              border:2.5px solid rgba(255,255,255,.9);
              box-shadow:0 2px 8px rgba(0,0,0,0.3),0 0 12px rgba(100,210,255,0.25);
              font-family:-apple-system,'SF Pro Display','Inter',sans-serif;
            ">${i + 1}</div>`,
            iconSize: [30, 30], iconAnchor: [15, 15]
          })
        }).bindPopup(`<div style="font-family:'Noto Sans SC',sans-serif;"><b style="font-size:14px;">${p.name}</b><br><span style="color:#666;font-size:12px;">${p.city}${p.price!=null?' · '+(p.price==0?'免费':'¥'+p.price.toFixed(0)):''}</span></div>`).addTo(map);
        marker._poiIdx = i;
        markers.push(marker);
      });

      const latlngs = pois.map(p => [p.lat, p.lon]);
      if (latlngs.length > 1) {
        L.polyline(latlngs, { color: '#0071E3', weight: 3, opacity: 0.6, dashArray: '10,8', lineCap: 'round' }).addTo(map);
        L.polyline(latlngs, { color: '#0071E3', weight: 8, opacity: 0.08 }).addTo(map);
      }

      const group = L.featureGroup(markers);
      map.fitBounds(group.getBounds().pad(0.3));
      if (map.getZoom() < 11) map.setZoom(11);

      this.routeMap = map;
    },

    renderPoiMap() {
      const container = document.getElementById('poiMap');
      if (!container) return;
      if (this.poiMap) { this.poiMap.remove(); this.poiMap = null; }

      const valid = this.poiList.filter(p => p.lat && p.lon);
      if (!valid.length) return;

      const map = L.map(container);
      L.tileLayer('https://webrd0{s}.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}', {
        subdomains: '1234', maxZoom: 18, attribution: '&copy; 高德地图'
      }).addTo(map);

      const markers = [];
      valid.forEach((p, idx) => {
        const color = p.price === 0 ? '#7a9e7e' : '#0d7377';
        const priceText = p.price === 0 ? '免费' : '¥' + p.price.toFixed(0);
        const m = L.circleMarker([p.lat, p.lon], {
          radius: 5, color, fillColor: color, fillOpacity: 0.7, weight: 1
        }).bindPopup(`<b>${p.name}</b><br>${p.city} | ${priceText}`).addTo(map);
        m._poiIdx = idx;
        markers.push(m);
      });

      map.fitBounds(L.featureGroup(markers).getBounds().pad(0.1));
      this.poiMap = map;
    },

    // ── Heatmap ──
    async loadHeatmap() {
      try {
        const res = await fetch('/api/heatmap');
        const data = await res.json();
        if (data.error) return;
        this.renderHeatmapTable(data);
      } catch (e) {}
    },

    renderHeatmapTable(data) {
      const container = document.getElementById('heatmapContainer');
      if (!container) return;
      const ut = data.user_types || [];
      const rt = data.route_types || [];
      const matrix = data.probability_matrix || [];

      let html = '<table class="hm-table"><thead><tr><th></th>';
      rt.forEach(r => { html += `<th>${r}</th>`; });
      html += '</tr></thead><tbody>';
      ut.forEach((u, i) => {
        html += `<tr><td class="row-header">${u}</td>`;
        (matrix[i] || []).forEach(val => {
          const pct = (val * 100).toFixed(1);
          const intensity = Math.min(val * 3, 1);
          const bg = `rgba(196,101,74,${intensity.toFixed(2)})`;
          const color = intensity > 0.5 ? 'white' : '#4A4541';
          html += `<td style="background:${bg};color:${color}">${pct}%</td>`;
        });
        html += '</tr>';
      });
      html += '</tbody></table>';
      container.innerHTML = html;
    },

    // ── Helpers ──
    renderMarkdown(text) {
      if (!text) return '';
      return text
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        .replace(/\n/g, '<br>')
        .replace(/- (.*?)(?=<br>|$)/g, '&bull; $1');
    },

    companionLabel(val) {
      const m = { solo: '独自', couple: '伴侣', family_with_kids: '亲子', family_no_kids: '家庭', friends: '朋友', colleagues: '同事' };
      return m[val] || val;
    },

    durationLabel(val) {
      const m = { half_day_1d: '半天-1天', '2d1n': '2天1夜', '3d2n': '3天2夜', ge4d: '4天以上' };
      return m[val] || val;
    },
  };
}
