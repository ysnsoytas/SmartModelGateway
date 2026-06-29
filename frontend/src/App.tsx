import React, { useState, useEffect, useRef } from 'react';
import { 
  FileText, 
  PenTool, 
  Layers, 
  Trophy, 
  UploadCloud, 
  Play, 
  Check, 
  Copy, 
  Image as ImageIcon, 
  Clock, 
  Coins, 
  AlertTriangle, 
  X,
  Sparkles
} from 'lucide-react';

interface Category {
  id: string;
  display_name: string;
  prompt_version?: number;
  prompt_hash?: string;
}

interface ModelRanking {
  rank: number;
  model: string;
  api_model_id: string;
  source: string;
  score: number;
  latency_ms: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  runs: number;
  is_validation: boolean;
}

interface OCRResult {
  success: boolean;
  content?: string;
  error?: string;
  latency_ms: number;
  total_tokens: number;
  input_tokens: number;
  output_tokens: number;
  efficiency_per_1k_input_tokens?: number;
}

const API_BASE = 'http://127.0.0.1:8000'; // FastAPI backend server address

export default function App() {
  const [categories, setCategories] = useState<Category[]>([]);
  const [activeCategory, setActiveCategory] = useState<string>('');
  const [rankings, setRankings] = useState<ModelRanking[]>([]);
  const [selectedModel, setSelectedModel] = useState<ModelRanking | null>(null);
  
  // OCR states
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [ocrResult, setOcrResult] = useState<OCRResult | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [toastMsg, setToastMsg] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState<boolean>(false);
  
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Fetch categories on mount
  useEffect(() => {
    fetch(`${API_BASE}/api/categories`)
      .then(res => res.json())
      .then(data => {
        if (data.categories && data.categories.length > 0) {
          setCategories(data.categories);
          setActiveCategory(data.categories[0].id);
        }
      })
      .catch(err => {
        console.error("Kategoriler yuklenemedi:", err);
        setError("API sunucusuna baglanilamadi. Lutfen backend'in calistigindan emin olun.");
      });
  }, []);

  // Fetch rankings whenever category changes
  useEffect(() => {
    if (!activeCategory) return;
    
    setRankings([]);
    fetch(`${API_BASE}/api/rankings?category=${activeCategory}`)
      .then(res => res.json())
      .then(data => {
        if (data.rankings) {
          setRankings(data.rankings);
          if (data.rankings.length > 0) {
            setSelectedModel(data.rankings[0]); // Select rank #1 by default
          }
        }
      })
      .catch(err => {
        console.error("Siralama yuklenemedi:", err);
        setError("Kategori siralamasi yuklenirken hata olustu.");
      });
  }, [activeCategory]);

  const showToast = (message: string) => {
    setToastMsg(message);
    setTimeout(() => {
      setToastMsg(null);
    }, 2500);
  };

  // Drag and drop handlers
  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      processFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      processFile(e.target.files[0]);
    }
  };

  const processFile = (selectedFile: File) => {
    if (!selectedFile.type.startsWith('image/')) {
      showToast("Lütfen sadece resim belgesi yükleyin.");
      return;
    }
    setFile(selectedFile);
    setError(null);
    setOcrResult(null);
    
    // Create preview
    const reader = new FileReader();
    reader.onloadend = () => {
      setPreviewUrl(reader.result as string);
    };
    reader.readAsDataURL(selectedFile);
  };

  const clearFile = (e: React.MouseEvent) => {
    e.stopPropagation();
    setFile(null);
    setPreviewUrl(null);
    setOcrResult(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  // Run OCR
  const handleRunOCR = async () => {
    if (!file || !selectedModel || !activeCategory) return;
    
    setLoading(true);
    setError(null);
    setOcrResult(null);
    
    const formData = new FormData();
    formData.append('file', file);
    formData.append('category', activeCategory);
    formData.append('model_id', selectedModel.model);
    formData.append('source', selectedModel.source);
    if (selectedModel.api_model_id) {
      formData.append('api_model_id', selectedModel.api_model_id);
    }

    try {
      const response = await fetch(`${API_BASE}/api/ocr`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        const errDetail = await response.json();
        throw new Error(errDetail.detail || 'OCR işlemi başarısız oldu.');
      }

      const result = await response.json();
      if (result.success === false) {
        setError(result.error || "OCR Hatası.");
      } else {
        setOcrResult(result);
        showToast("OCR Başarıyla Tamamlandı!");
      }
    } catch (err: any) {
      console.error(err);
      setError(err.message || "OCR çalıştırılırken bağlantı hatası oluştu.");
    } finally {
      setLoading(false);
    }
  };

  const handleCopyText = () => {
    if (ocrResult?.content) {
      navigator.clipboard.writeText(ocrResult.content);
      showToast("Metin panoya kopyalandı!");
    }
  };

  // Get icon for categories
  const getCategoryIcon = (id: string) => {
    switch (id) {
      case 'invoice':
        return <FileText size={18} />;
      case 'hand_written':
        return <PenTool size={18} />;
      case 'form':
        return <Layers size={18} />;
      default:
        return <FileText size={18} />;
    }
  };

  const formatModelName = (fullname: string) => {
    if (fullname.includes('::')) {
      return fullname.split('::')[1];
    }
    return fullname;
  };

  return (
    <>
      {/* Navbar header */}
      <header className="app-header">
        <div className="container header-content">
          <div className="logo-group">
            <div className="logo-icon">SM</div>
            <div>
              <div className="logo-title">SmartModel Gateway</div>
              <div className="logo-subtitle">OCR Validator Sandbox</div>
            </div>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
            <Sparkles size={16} className="toast-success-icon" />
            <span>Kategori Şampiyonları Modeli Arayüzü</span>
          </div>
        </div>
      </header>

      {/* Main Grid */}
      <main className="container main-grid">
        {/* Left Side: Categories and Model Rankings */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          
          {/* Categories Selector */}
          <section className="panel-card">
            <h2 className="panel-title">
              {getCategoryIcon(activeCategory)}
              Kategoriler
            </h2>
            <div className="category-list">
              {categories.map((cat) => (
                <div 
                  key={cat.id} 
                  className={`category-item ${activeCategory === cat.id ? 'active' : ''}`}
                  onClick={() => {
                    setActiveCategory(cat.id);
                    setOcrResult(null);
                  }}
                >
                  <div className="cat-details">
                    <span className="cat-icon-wrapper">
                      {getCategoryIcon(cat.id)}
                    </span>
                    <span className="cat-name">{cat.display_name}</span>
                  </div>
                  <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                    v{cat.prompt_version}
                  </span>
                </div>
              ))}
            </div>
          </section>

          {/* Leaders Board */}
          <section className="panel-card" style={{ flex: 1 }}>
            <h2 className="panel-title">
              <Trophy size={18} style={{ color: '#fbbf24' }} />
              Şampiyonlar Sıralaması (Validation)
            </h2>
            {rankings.length === 0 ? (
              <div className="empty-state">
                <p className="empty-state-text">Bu kategori için sıralama bulunamadı.</p>
              </div>
            ) : (
              <div className="leaders-container">
                {rankings.map((model) => (
                  <div 
                    key={model.model} 
                    className={`leader-item ${selectedModel?.model === model.model ? 'selected' : ''}`}
                    onClick={() => {
                      setSelectedModel(model);
                      setOcrResult(null);
                    }}
                  >
                    <div className={`rank-badge rank-${model.rank}`}>
                      {model.rank}
                    </div>
                    <div className="model-info-grp">
                      <div className="model-name-label" title={model.model}>
                        {formatModelName(model.model)}
                      </div>
                      <div className="model-source-label">
                        <span>{model.source}</span>
                        {!model.is_validation && (
                          <span className="badge-prelim">Pre-Test</span>
                        )}
                      </div>
                    </div>
                    <div className="score-badge">
                      <div className="score-value">{model.score}%</div>
                      <div className="score-metric">Avg OCR</div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>

        {/* Right Side: Document Upload and Live Execution */}
        <section className="panel-card" style={{ display: 'flex', flexDirection: 'column' }}>
          <div className="sandbox-header">
            <div>
              <span className="logo-subtitle" style={{ color: 'var(--color-primary)' }}>OCR TEST ALANI</span>
              <h2 className="sandbox-model-title">
                {selectedModel ? formatModelName(selectedModel.model) : 'Model Seçilmedi'}
              </h2>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', marginTop: '0.15rem' }}>
                Kaynak: <strong>{selectedModel?.source}</strong> | Model ID: <code>{selectedModel?.api_model_id}</code>
              </p>
            </div>
          </div>

          {/* Drag & Drop File Zone */}
          <div 
            className={`upload-zone ${dragActive ? 'dragover' : ''}`}
            onDragEnter={handleDrag}
            onDragLeave={handleDrag}
            onDragOver={handleDrag}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
          >
            <input 
              ref={fileInputRef}
              type="file" 
              style={{ display: 'none' }} 
              accept="image/*"
              onChange={handleFileChange}
            />
            
            {previewUrl ? (
              <div className="preview-container" onClick={(e) => e.stopPropagation()}>
                <img src={previewUrl} alt="Yüklenen belge önizleme" className="preview-image" />
                <button className="clear-preview-btn" onClick={clearFile} title="Belgeyi Kaldır">
                  <X size={16} />
                </button>
              </div>
            ) : (
              <>
                <UploadCloud size={40} className="upload-icon" />
                <div>
                  <p className="upload-text">OCR yapılacak belgeyi yükleyin</p>
                  <p className="upload-subtext">Resmi sürükleyip bırakın veya seçmek için tıklayın</p>
                </div>
                <p className="upload-subtext">Desteklenen formatlar: PNG, JPG, JPEG</p>
              </>
            )}
          </div>

          {/* Error Message */}
          {error && (
            <div style={{ 
              marginTop: '1rem', 
              padding: '0.75rem 1rem', 
              backgroundColor: '#fef2f2', 
              border: '1px solid #fee2e2', 
              borderRadius: 'var(--radius-md)', 
              color: 'var(--color-error)',
              display: 'flex',
              alignItems: 'center',
              gap: '0.5rem',
              fontSize: '0.85rem'
            }}>
              <AlertTriangle size={16} />
              <span>{error}</span>
            </div>
          )}

          {/* Run Button */}
          <div className="action-row">
            <button 
              className="btn-primary"
              disabled={!file || !selectedModel || loading}
              onClick={handleRunOCR}
            >
              {loading ? (
                <>
                  <Clock size={18} className="loader-spinner" />
                  <span>OCR İşleniyor...</span>
                </>
              ) : (
                <>
                  <Play size={18} />
                  <span>OCR Çıktısını Al</span>
                </>
              )}
            </button>
          </div>

          {/* Performance Metrikleri Dashboard */}
          {ocrResult && (
            <div className="metrics-row">
              <div className="metric-widget">
                <div className="metric-widget-val">
                  {ocrResult.latency_ms > 1000 
                    ? `${(ocrResult.latency_ms / 1000).toFixed(2)}s` 
                    : `${ocrResult.latency_ms}ms`}
                </div>
                <div className="metric-widget-label">
                  <Clock size={10} style={{ marginRight: '0.2rem', verticalAlign: 'middle' }} />
                  GECİKME
                </div>
              </div>
              <div className="metric-widget">
                <div className="metric-widget-val">{ocrResult.input_tokens}</div>
                <div className="metric-widget-label">
                  <Coins size={10} style={{ marginRight: '0.2rem', verticalAlign: 'middle' }} />
                  GİRİŞ TOKEN
                </div>
              </div>
              <div className="metric-widget">
                <div className="metric-widget-val">{ocrResult.output_tokens}</div>
                <div className="metric-widget-label">
                  <Coins size={10} style={{ marginRight: '0.2rem', verticalAlign: 'middle' }} />
                  ÇIKIŞ TOKEN
                </div>
              </div>
              <div className="metric-widget">
                <div className="metric-widget-val">{ocrResult.total_tokens}</div>
                <div className="metric-widget-label">TOTAL TOKEN</div>
              </div>
            </div>
          )}

          {/* Double Columns: Image View & Text Output */}
          <div className="ocr-workspace">
            {/* Left Column: Uploaded Image */}
            <div className="workspace-column">
              <div className="column-header">
                <span>Yüklenen Belge</span>
                {file && <span style={{ fontSize: '0.75rem', textTransform: 'none', color: 'var(--text-muted)' }}>{file.name}</span>}
              </div>
              <div className="viewbox-container">
                {previewUrl ? (
                  <div className="viewbox-image-wrapper">
                    <img src={previewUrl} alt="İşlenen Belge" className="viewbox-image" />
                  </div>
                ) : (
                  <div className="empty-state">
                    <ImageIcon size={32} className="empty-state-icon" />
                    <p className="empty-state-text">Önizlenecek belge bulunmuyor</p>
                    <p className="empty-state-subtext">Belge yüklediğinizde burada görünecektir</p>
                  </div>
                )}
              </div>
            </div>

            {/* Right Column: OCR Text Output */}
            <div className="workspace-column">
              <div className="column-header">
                <span>Çıktı Formatı (Transkripsiyon)</span>
                {ocrResult?.content && (
                  <button className="copy-btn" onClick={handleCopyText}>
                    <Copy size={12} />
                    Kopyala
                  </button>
                )}
              </div>
              <div className="viewbox-container">
                {loading ? (
                  <div className="empty-state">
                    <Clock size={32} className="empty-state-icon loader-spinner" style={{ color: 'var(--color-primary)' }} />
                    <p className="empty-state-text" style={{ color: 'var(--color-primary)' }}>OCR Modeli Çalıştırılıyor...</p>
                    <p className="empty-state-subtext">Model görseli analiz edip metne çeviriyor</p>
                  </div>
                ) : ocrResult?.content ? (
                  <div className="viewbox-text-wrapper">
                    {ocrResult.content}
                  </div>
                ) : (
                  <div className="empty-state">
                    <FileText size={32} className="empty-state-icon" />
                    <p className="empty-state-text">OCR çıktısı hazır değil</p>
                    <p className="empty-state-subtext">Görseli seçip "OCR Çıktısını Al" butonuna basın</p>
                  </div>
                )}
              </div>
            </div>
          </div>
        </section>
      </main>

      {/* Toast alert */}
      {toastMsg && (
        <div className="toast-msg">
          <Check size={16} className="toast-success-icon" />
          <span>{toastMsg}</span>
        </div>
      )}
    </>
  );
}
