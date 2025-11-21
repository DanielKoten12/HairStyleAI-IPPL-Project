from typing import List, Dict

# Ini rule awal.
# Kunci pertama: face_shape
# Kunci kedua: hair_type
# Value: list rekomendasi gaya rambut
#
# Catatan:
# - Kamu bisa edit/tambah sesuai ilmu stylist salon kamu
# - Nama style + "why" bakal ditampilkan di UI ke user

RECOMMENDATION_RULES: Dict[str, Dict[str, List[Dict[str, str]]]] = {
    "oval": {
        "straight_fine": [
            {
                "style_id": "curtain_bangs_layers",
                "name": "Curtain Bangs + Layer Tipis",
                "why": "Memberi ilusi volume di rambut lurus tipis, dan wajah oval cocok dengan poni belah tengah."
            },
            {
                "style_id": "soft_long_layers",
                "name": "Layer Panjang Lembut",
                "why": "Layer panjang membantu bikin rambut terlihat lebih bervolume tanpa bikin wajah kelihatan lebih panjang."
            }
        ],
        "straight_thick": [
            {
                "style_id": "sleek_long_cut",
                "name": "Sleek Long Cut",
                "why": "Wajah oval fleksibel banget; potongan lurus panjang terlihat elegan di rambut tebal."
            },
            {
                "style_id": "face_framing_layers",
                "name": "Frame Layers",
                "why": "Layer di sekitar pipi bikin bentuk muka makin balance dan tidak terlalu tajam."
            }
        ],
        "wavy_loose": [
            {
                "style_id": "soft_beach_waves",
                "name": "Soft Beach Waves",
                "why": "Wave lembut + oval = kombinasi natural, effortless, cocok buat look kasual."
            },
            {
                "style_id": "wolf_cut_light",
                "name": "Wolf Cut Ringan",
                "why": "Sedikit shag / wolf cut kasih tekstur tanpa terlalu liar di wave ringan."
            }
        ],
        "wavy_defined": [
            {
                "style_id": "layered_shag",
                "name": "Layered Shag / Wolf Cut",
                "why": "Wave jelas akan kelihatan dimensional banget kalau diberi layer bertahap."
            },
            {
                "style_id": "curtain_bangs_texture",
                "name": "Curtain Bangs Tekstur",
                "why": "Poni belah tengah tekstur bantu frame wajah oval dengan sangat natural."
            }
        ],
        "curly": [
            {
                "style_id": "curly_round_layers",
                "name": "Curly Round Layers",
                "why": "Layer bundar menjaga volume curly tanpa bikin bagian bawah terlalu berat."
            },
            {
                "style_id": "shoulder_length_curl",
                "name": "Keriting Medium Bahu",
                "why": "Panjang medium kasih bounce alami, aman untuk wajah oval karena proporsinya netral."
            }
        ],
        "coily": [
            {
                "style_id": "shape_up_coily",
                "name": "Shape-up Coily Rounded",
                "why": "Bentuk bulat rapih bikin wajah oval terlihat seimbang dan fokus di mata."
            },
            {
                "style_id": "tapered_coily",
                "name": "Tapered Coily Cut",
                "why": "Bagian samping sedikit mengecil, atas tetap tebal — modern & strong."
            }
        ],
    },

    "round": {
        "straight_fine": [
            {
                "style_id": "long_face_frame",
                "name": "Layer Panjang Nge-frame",
                "why": "Layer jatuh di bawah dagu bantu bikin wajah terlihat sedikit lebih panjang."
            },
            {
                "style_id": "side_part_sleek",
                "name": "Belah Samping Rapi",
                "why": "Belah samping bantu pecah simetri wajah bulat dan memberi dimensi."
            }
        ],
        "straight_thick": [
            {
                "style_id": "long_straight_with_faceframe",
                "name": "Lurus Panjang + Frame Wajah",
                "why": "Rambut lurus panjang menambah garis vertikal, membantu slim look buat wajah bulat."
            }
        ],
        "wavy_loose": [
            {
                "style_id": "loose_waves_below_chin",
                "name": "Wave Lembut di Bawah Dagu",
                "why": "Volume dimulai di bawah pipi, bantu elongate wajah bulat."
            }
        ],
        "wavy_defined": [
            {
                "style_id": "textured_lob_sidepart",
                "name": "Textured Lob + Belah Samping",
                "why": "Gelombang tegas di bawah pipi bikin ilusi rahang lebih defined."
            }
        ],
        "curly": [
            {
                "style_id": "layered_curly_below_cheek",
                "name": "Curly Layer di Bawah Pipi",
                "why": "Volume di bawah pipi bikin wajah bulat kelihatan lebih tirus."
            }
        ],
        "coily": [
            {
                "style_id": "tapered_volume_top",
                "name": "Tapered Volume Atas",
                "why": "Volume vertikal di atas bantu memanjangkan proporsi wajah bulat."
            }
        ]
    },

    "square": {
        "straight_fine": [
            {
                "style_id": "soft_side_bangs",
                "name": "Side Bangs Lembut",
                "why": "Membuat rahang square kelihatan lebih lembut."
            }
        ],
        "straight_thick": [
            {
                "style_id": "face_layer_round_edge",
                "name": "Layer Lembut Mengitari Rahang",
                "why": "Membulatkan sisi rahang supaya gak terlalu tajam."
            }
        ],
        "wavy_loose": [
            {
                "style_id": "soft_waves_faceframe",
                "name": "Wavy Lembut + Frame Wajah",
                "why": "Wave bikin garis rahang terlihat lebih halus dan feminin."
            }
        ],
        "wavy_defined": [
            {
                "style_id": "shaggy_wave",
                "name": "Shaggy Waves",
                "why": "Tekstur acak nge-break garis rahang yang tegas."
            }
        ],
        "curly": [
            {
                "style_id": "rounded_curly_shape",
                "name": "Curly Rounded Shape",
                "why": "Bentuk bulat halusin sudut rahang square."
            }
        ],
        "coily": [
            {
                "style_id": "rounded_afro_line",
                "name": "Rounded Coily Shape",
                "why": "Shape bulat ngasih vibe balance lawan rahang kotak."
            }
        ]
    },

    # fallback lain (heart, triangle, long) bisa kamu isi nanti
    # sementara kalau belum ada rule tertentu, nanti kita fallback generic
}


def suggest_styles(face_shape: str, hair_type: str):
    """
    Cari rekomendasi berdasarkan bentuk wajah + tipe rambut.
    Kalau gak ada match spesifik, kita fallback.
    """
    face_shape = face_shape.lower()
    hair_type = hair_type.lower()

    # 1. Coba dapat rules spesifik
    if face_shape in RECOMMENDATION_RULES:
        hair_bucket = RECOMMENDATION_RULES[face_shape]
        if hair_type in hair_bucket:
            return hair_bucket[hair_type]

    # 2. fallback: kalau shape ada tapi hair_type gak ketemu → ambil semua style shape itu
    if face_shape in RECOMMENDATION_RULES:
        all_styles = []
        for _, styles in RECOMMENDATION_RULES[face_shape].items():
            all_styles.extend(styles)
        if all_styles:
            return all_styles

    # 3. fallback global generic
    return [
        {
            "style_id": "layer_general",
            "name": "Layer Panjang",
            "why": "Layer panjang cenderung aman di banyak bentuk wajah dan tipe rambut."
        },
        {
            "style_id": "soft_face_frame",
            "name": "Layer Mengikuti Wajah",
            "why": "Frame lembut di sekitar pipi/dagu bantu menyeimbangkan fitur muka."
        }
    ]
