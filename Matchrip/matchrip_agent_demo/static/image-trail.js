// Image Trail — 鼠标图片轨迹效果（移植自 react-bits ImageTrailVariant1）
(function(){
  if(typeof gsap==='undefined'){console.warn('Image Trail requires GSAP');return;}

  var cityImages=[
    '/static/poi-photos/南京中山陵.jpeg',
    '/static/poi-photos/南京中山陵_2.jpeg',
    '/static/poi-photos/南京夫子庙.jpeg',
    '/static/poi-photos/南京夫子庙_2.jpeg',
    '/static/poi-photos/南通濠河.jpeg',
    '/static/poi-photos/南通濠河_2.jpeg',
    '/static/poi-photos/宿迁洪泽湖湿地.jpeg',
    '/static/poi-photos/宿迁洪泽湖湿地_2.jpeg',
    '/static/poi-photos/常州市.jpeg',
    '/static/poi-photos/常州市_2.jpeg',
    '/static/poi-photos/常州春秋淹城.jpeg',
    '/static/poi-photos/常州春秋淹城_2.jpeg',
    '/static/poi-photos/常州溧阳天目湖.jpeg',
    '/static/poi-photos/常州溧阳天目湖_2.jpeg',
    '/static/poi-photos/徐州云龙湖.jpeg',
    '/static/poi-photos/徐州云龙湖_2.jpeg',
    '/static/poi-photos/扬州瘦西湖.jpeg',
    '/static/poi-photos/扬州瘦西湖_2.jpeg',
    '/static/poi-photos/无锡三国水浒城.jpeg',
    '/static/poi-photos/无锡三国水浒城_2.jpeg',
    '/static/poi-photos/无锡惠山古镇.jpeg',
    '/static/poi-photos/无锡惠山古镇_2.jpeg',
    '/static/poi-photos/无锡灵山大佛.jpeg',
    '/static/poi-photos/无锡灵山大佛_2.jpeg',
    '/static/poi-photos/无锡鼋头渚.jpeg',
    '/static/poi-photos/无锡鼋头渚_2.jpeg',
    '/static/poi-photos/泰州市溱湖湿地公园.jpeg',
    '/static/poi-photos/泰州溱湖湿地公园.jpeg',
    '/static/poi-photos/淮安周恩来故里.jpeg',
    '/static/poi-photos/淮安周恩来故里_2.jpeg',
    '/static/poi-photos/盐城中华麋鹿园.jpeg',
    '/static/poi-photos/盐城中华麋鹿园_2.jpeg',
    '/static/poi-photos/苏州同里古镇.jpeg',
    '/static/poi-photos/苏州同里古镇_2.jpeg',
    '/static/poi-photos/苏州吴中太湖.jpeg',
    '/static/poi-photos/苏州吴中太湖_2.jpeg',
    '/static/poi-photos/苏州周庄古镇.jpeg',
    '/static/poi-photos/苏州周庄古镇_2.jpeg',
    '/static/poi-photos/苏州市金鸡湖.jpeg',
    '/static/poi-photos/苏州沙家浜-虞山尚湖.jpeg',
    '/static/poi-photos/苏州沙家浜-虞山尚湖_2.jpeg',
    '/static/poi-photos/苏州留园.jpeg',
    '/static/poi-photos/苏州虎丘山.jpeg',
    '/static/poi-photos/苏州金鸡湖.jpeg',
    '/static/poi-photos/连云港花果山.jpeg',
    '/static/poi-photos/连云港花果山_2.jpeg',
    '/static/poi-photos/连云港连岛景区.jpeg',
    '/static/poi-photos/连云港连岛景区.png',
    '/static/poi-photos/镇江句容茅山.jpeg',
    '/static/poi-photos/镇江句容茅山.png',
    '/static/poi-photos/镇江金山焦山北固山.jpeg',
    '/static/poi-photos/镇江金山焦山北固山_2.jpeg'
  ];

  function lerp(a,b,n){return(1-n)*a+n*b;}
  function getMouseDistance(p1,p2){
    var dx=p1.x-p2.x,dy=p1.y-p2.y;
    return Math.hypot(dx,dy);
  }

  function ImageItem(el){
    this.el=el;
    this.inner=el.querySelector('.trail-img-inner');
    this.rect=null;
    this.getRect();
    var self=this;
    this.resizeHandler=function(){
      gsap.set(self.el,{scale:1,x:0,y:0,opacity:0});
      self.getRect();
    };
    window.addEventListener('resize',this.resizeHandler);
  }
  ImageItem.prototype.getRect=function(){
    this.rect=this.el.getBoundingClientRect();
  };

  function ImageTrail(container){
    this.container=container;
    this.images=[];
    var imgs=container.querySelectorAll('.trail-img');
    for(var i=0;i<imgs.length;i++){
      this.images.push(new ImageItem(imgs[i]));
    }
    this.imagesTotal=this.images.length;
    this.imgPosition=0;
    this.zIndexVal=1;
    this.activeImagesCount=0;
    this.isIdle=true;
    this.threshold=50;
    this.mousePos={x:0,y:0};
    this.lastMousePos={x:0,y:0};
    this.cacheMousePos={x:0,y:0};

    var self=this;
    var handlePointerMove=function(ev){
      var rect=self.container.getBoundingClientRect();
      var clientX=ev.touches?ev.touches[0].clientX:ev.clientX;
      var clientY=ev.touches?ev.touches[0].clientY:ev.clientY;
      self.mousePos={x:clientX-rect.left,y:clientY-rect.top};
    };
    container.addEventListener('mousemove',handlePointerMove);
    container.addEventListener('touchmove',handlePointerMove);

    var initRender=function(ev){
      var rect=self.container.getBoundingClientRect();
      var clientX=ev.touches?ev.touches[0].clientX:ev.clientX;
      var clientY=ev.touches?ev.touches[0].clientY:ev.clientY;
      self.mousePos={x:clientX-rect.left,y:clientY-rect.top};
      self.cacheMousePos={x:self.mousePos.x,y:self.mousePos.y};
      requestAnimationFrame(function(){self.render();});
      container.removeEventListener('mousemove',initRender);
      container.removeEventListener('touchmove',initRender);
    };
    container.addEventListener('mousemove',initRender);
    container.addEventListener('touchmove',initRender);
  }

  ImageTrail.prototype.render=function(){
    var distance=getMouseDistance(this.mousePos,this.lastMousePos);
    this.cacheMousePos.x=lerp(this.cacheMousePos.x,this.mousePos.x,0.1);
    this.cacheMousePos.y=lerp(this.cacheMousePos.y,this.mousePos.y,0.1);

    if(distance>this.threshold){
      this.showNextImage();
      this.lastMousePos={x:this.mousePos.x,y:this.mousePos.y};
    }
    if(this.isIdle&&this.zIndexVal!==1){
      this.zIndexVal=1;
    }
    var self=this;
    requestAnimationFrame(function(){self.render();});
  };

  ImageTrail.prototype.showNextImage=function(){
    ++this.zIndexVal;
    this.imgPosition=this.imgPosition<this.imagesTotal-1?this.imgPosition+1:0;
    var img=this.images[this.imgPosition];
    var self=this;

    gsap.killTweensOf(img.el);
    gsap.timeline({
      onStart:function(){self.onImageActivated();},
      onComplete:function(){self.onImageDeactivated();}
    })
    .fromTo(img.el,{
      opacity:1,scale:1,zIndex:this.zIndexVal,
      x:this.cacheMousePos.x-img.rect.width/2,
      y:this.cacheMousePos.y-img.rect.height/2
    },{
      duration:0.4,ease:'power1',
      x:this.mousePos.x-img.rect.width/2,
      y:this.mousePos.y-img.rect.height/2
    },0)
    .to(img.el,{
      duration:0.4,ease:'power3',
      opacity:0,scale:0.2
    },0.4);
  };

  ImageTrail.prototype.onImageActivated=function(){
    this.activeImagesCount++;
    this.isIdle=false;
  };
  ImageTrail.prototype.onImageDeactivated=function(){
    this.activeImagesCount--;
    if(this.activeImagesCount===0)this.isIdle=true;
  };

  function init(){
    var splash=document.getElementById('splash');
    if(!splash)return;

    var trailContainer=document.createElement('div');
    trailContainer.className='image-trail-container';
    for(var i=0;i<cityImages.length;i++){
      var imgDiv=document.createElement('div');
      imgDiv.className='trail-img';
      var inner=document.createElement('div');
      inner.className='trail-img-inner';
      inner.style.backgroundImage='url('+cityImages[i]+')';
      imgDiv.appendChild(inner);
      trailContainer.appendChild(imgDiv);
    }
    splash.insertBefore(trailContainer,splash.firstChild);

    new ImageTrail(trailContainer);
  }

  if(document.readyState==='loading'){
    document.addEventListener('DOMContentLoaded',init);
  }else{
    init();
  }
})();
