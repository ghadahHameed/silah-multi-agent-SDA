<div dir="rtl">

# SILAH: نظام وكلاء ذكيين للتواصل مع الشركات (B2B)

[English](README.md) | [العربية](README.ar.md)

نظام ذكاء اصطناعي متعدد الوكلاء (Multi-Agent) ياخذ وصف منتجك، ويطلّع لك إيميلات تواصل مخصصة لشركات سعودية. يحدد القطاعات اللي ممكن تشتري المنتج، ويرتّب 500 شركة حسب مدى مناسبتها له، ويكتب مسودة إيميل لكل شركة من الأنسب. كل مسودة يراجعها شخص، وما ينرسل شي بدون موافقته.

مبني باستخدام Python و LangChain و OpenAI API و Sentence Transformers و Pydantic.

**حالة المشروع:** نسخة أولية تعمل بالكامل (Functional MVP)

*اسم "صلة" (SILAH) يعني connection.*

## بيان المشكلة

أكبر مشكلة في مبيعات الشركات (B2B Outreach) هي اختيار الشركات، مو كتابة الإيميل. كتابة الإيميل سهلة، الصعب تعرف لمين تكتب. أدوات كثيرة ترتّب الشركات حسب حجمها، فتطلع القائمة كلها أكبر البنوك وشركات الاتصالات مهما كان المنتج. والطريقة اليدوية تاخذ وقت كثير: تفهم مين يشتري المنتج، وتفلتر الشركات حسب المدينة، وتقرأ وصف كل شركة، وترتّبها، وبعدين تكتب لكل وحدة إيميل خاص فيها.

## الحل

SILAH يشغّل ثلاثة وكلاء ذكاء اصطناعي، واحد بعد الثاني:

- **Agent 1، اكتشاف العملاء (Prospect Discovery):** يقرأ المنتج ويوصف المشتري المثالي. إذا كان الوصف عام بزيادة، يسأل سؤال توضيحي واحد بدل ما يخمّن.
- **Agent 2، التأهيل والترتيب (Qualification & Prioritization):** يفلتر الـ 500 شركة حسب المدينة والقطاع، وبعدين يقيّم اللي بقى. جزئين من التقييم قواعد ثابتة (القطاع والإيرادات)، وجزء حكم من الذكاء الاصطناعي (هل نشاط الشركة يحتاج المنتج؟). كل شركة لها سبب مكتوب، حتى اللي انرفضت.
- **Agent 3، التواصل (Outreach):** يكتب إيميل مخصص لكل شركة في القائمة، مبني على نشاطها وسبب اختيارها. ما يستخدم إلا المعلومات اللي عنده.
- **موافقة بشرية (Human-in-the-Loop):** الإيميلات مسودات بس. شخص يراجعها ويوافق على كل وحدة قبل ما تنرسل.

> ⚠️ **تنبيه:** درجة التوافق (fit score) تقدير لمدى مناسبة الشركة للمنتج حسب البيانات. ما تتنبأ إذا الشركة بترد أو بتشتري.

## كيف يشتغل

```mermaid
flowchart TD
    A["المنتج، بيانات المرسل، المدينة، عدد الشركات"] --> B["Agent 1: اكتشاف العملاء<br/>وصف المشتري، أو سؤال توضيحي"]
    B --> C["Agent 2: التأهيل والترتيب<br/>500 شركة ← المدينة ← القطاع ← أفضل 20 ← تقييم بالذكاء الاصطناعي"]
    C --> D["Agent 3: التواصل<br/>مسودة مخصصة لكل شركة"]
    D --> E{"مراجعة بشرية"}
    E -- موافقة --> F["ينرسل الإيميل"]
    E -- رفض --> G["ما ينرسل، والقرار ينسجّل"]
```

معادلة التوافق في Agent 2:

</div>

```
fit_score = 0.30 × industry_score     (rule-based)
          + 0.30 × revenue_score      (rule-based)
          + 0.40 × description_score  (AI judgment)
```

<div dir="rtl">

بس أقوى 20 شركة توصل لمرحلة التقييم بالذكاء الاصطناعي، فتكلفة التشغيل تقريباً ثابتة مهما كبرت البيانات.

## مثال

تشغيل حقيقي. بيانات المرسل وهمية، وما انرسل شي.

**المدخلات:** منتج *CyberAware*: منصة B2B تساعد الشركات تدرّب موظفينها على التوعية بالأمن السيبراني، ومخاطر التصيّد (Phishing)، وأفضل ممارسات الأمان. المدينة: الرياض. عدد الشركات: 5.

**Agent 2:** اختار قطاعات *Cybersecurity* و *Information Technology* و *Software* و *Technology*، وبعدين صفّى القائمة كذا:

</div>

`500 companies → 213 in Riyadh → 92 in a matching industry → 20 scored → top 5`

<div dir="rtl">

| الشركة | درجة التوافق | سبب الاختيار (مختصر) | Agent 3 |
|---|---|---|---|
| حلول من stc | 0.94 | مزوّد خدمات تقنية يركّز على الأمن السيبراني والخدمات المُدارة، يحتاج التدريب لموظفينه وممكن يقدّمه لعملائه | ما عندها إيميل: انحطّت للبحث اليدوي |
| علم | 0.92 | شركة حلول تقنية للجهات الحكومية والشركات، تتعامل مع أنظمة حساسة | ما عندها إيميل: انحطّت للبحث اليدوي |
| Smart Holdings 39 *(وهمية)* | 0.90 | مزوّد أنظمة تقنية للشركات، موظفينه يتعاملون مع أنظمة حساسة | ما عندها إيميل: انحطّت للبحث اليدوي |
| إجادة للأنظمة | 0.88 | شركة خدمات تقنية تدير أنظمة حساسة | انكتب لها إيميل |
| MIS | 0.86 | شركة تكامل أنظمة تقنية، موظفينها يحتاجون توعية أمنية | انكتب لها إيميل |

**Agent 3:** هذي مسودة إجادة:

</div>

> **Subject:** Cybersecurity awareness for Ejada Systems
>
> Dear Ejada Systems team,
>
> As an IT services company delivering digital transformation and technology solutions, Ejada Systems works across environments where employees may handle sensitive systems and information. Maintaining strong security practices therefore depends not only on technology, but also on employee awareness.
>
> CyberAware helps organizations train employees on cybersecurity awareness, phishing risks, and security best practices. It could support Ejada Systems in giving its teams practical guidance for recognizing phishing attempts and following safer day-to-day security practices.
>
> Would a brief 15–20 minute call be useful to explore whether CyberAware is relevant to your employee awareness needs?
>
> Best regards,<br/>
> Ghadah<br/>
> Silah AI<br/>
> ghadah@silah.example<br/>
> +966500000000

<div dir="rtl">

كل معلومة في الإيميل مأخوذة من المدخلات: وصف الشركة في البيانات (*"IT services company delivering digital transformation and technology solutions"*)، ووصف المنتج. والثلاث شركات اللي ما عندها إيميل توضّح دور الموافقة البشرية في النظام: انحطّت للبحث اليدوي بدل ما تنتجاهل بصمت.

## المميزات الرئيسية

- **ترتيب مفهوم ومبرّر:** درجة كل شركة مقسومة لأجزائها، وسجل كامل لكل الشركات، حتى اللي انرفضت وسبب رفضها، ينحفظ في ملف.
- **يسأل بدل ما يخمّن:** إذا الوصف عام بزيادة وما يوضح مين يشتري المنتج، يرجّع سؤال توضيحي.
- **إيميلات مبنية على معلومات حقيقية:** Agent 3 يمشي على قاعدة "ما فيه دليل، ما فيه ادعاء" (No Evidence, No Claim). ما يخترع أرقام ولا عملاء ولا نتائج، وما يدّعي إنه تواصل معهم قبل.
- **موافقة بشرية قبل الإرسال:** تشغيل النظام يكتب مسودات بس. كل إرسال يحتاج موافقة صريحة، وما تنرسل المسودة مرتين، وكل قرار ينسجّل مع اسم المراجع والوقت.
- **فحص تلقائي للمسودات:** ينبّه إذا المسودة تدّعي تواصل سابق، أو ما فيها اسم المرسل، أو فيها خانات ما تعبّت (placeholders)، أو قصيرة بزيادة.
- **تكلفة محدودة:** التقييم بالذكاء الاصطناعي محدود بـ 20 شركة في كل تشغيل، والثلاث وكلاء يتقاسمون حد واحد للطلبات (Rate Limit)، مع إعادة محاولة تلقائية لما يصير خطأ مؤقت في الـ API.
- **حماية من حقن الأوامر (Prompt Injection):** نصوص الشركات والمنتج تنعلّم كبيانات غير موثوقة في أوامر Agent 2 و Agent 3، و Agent 2 يشيل العبارات اللي تشبه الأوامر قبل التقييم.
- **أخطاء ما توقف الشغل:** إذا فشلت شركة وحدة، تنحط للمراجعة البشرية والباقي يكمّل.

## التقنيات المستخدمة

| الجزء | التقنية |
|---|---|
| اللغة | Python |
| الوكلاء والأوامر | LangChain (`langchain-openai`, `langchain-core`) |
| الذكاء الاصطناعي: وصف المشتري، تحديد القطاعات، التقييم، الإيميلات | OpenAI API (موديل `gpt-5.6-luna`) |
| التشابه الدلالي، يشتغل محلياً | sentence-transformers (موديل `all-MiniLM-L6-v2`) |
| التحقق من البيانات | Pydantic |
| إعادة المحاولة | tenacity |
| إرسال الإيميلات | smtplib (Gmail, Outlook, Yahoo, iCloud) |
| تخزين اختياري | Supabase (`database.py`، ما يستخدمه النظام حالياً) |
| الاختبارات | pytest |

## المتطلبات

- **Python 3.13** (النسخة اللي انبنى واختُبر عليها المشروع)
- **مفتاح OpenAI API**
- **حوالي 2 جيجا مساحة** للمكتبات (أغلبها PyTorch) وموديل التشابه المحلي، اللي ينزل تلقائياً أول مرة
- **لإرسال الإيميلات (اختياري):** حساب Gmail مع [App Password](https://myaccount.google.com/apppasswords) من 16 حرف

## التثبيت والتشغيل

**1. نزّل الكود**

</div>

```bash
git clone https://github.com/ghadahHameed/silah-multi-agent-SDA.git
cd silah-multi-agent-SDA
```

<div dir="rtl">

**2. سوّ بيئة افتراضية ونزّل المكتبات**

</div>

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

<div dir="rtl">

**3. جهّز متغيرات البيئة:** انسخ `.env.example` باسم `.env` وحط مفتاحك فيه (شوف القسم الجاي).

**4. شغّل الديمو**

</div>

```bash
python demo_full_pipeline.py
```

<div dir="rtl">

> أول تشغيل ياخذ وقت أطول، لأن موديل التشابه ينزل ويتحمّل أول مرة.

## متغيرات البيئة

حطها في ملف `.env` في مجلد المشروع الرئيسي. ملف `.env` موجود في `.gitignore`، يعني ما ينرفع أبداً. **لا تشارك مفتاحك ولا ترفعه.**

| المتغير | مطلوب؟ | الوصف |
|---|---|---|
| `SILAH_OPENAI_API_KEY` | نعم | مفتاح OpenAI، تستخدمه الثلاث وكلاء |
| `OPENAI_MODEL` | لا | الموديل المستخدم. الافتراضي: `gpt-5.6-luna` |
| `SILAH_SMTP_SENDER_EMAIL` | للإرسال | حساب Gmail اللي يرسل الإيميلات |
| `SILAH_SMTP_APP_PASSWORD` | للإرسال | App Password للحساب (مو كلمة مرور الحساب) |
| `DEMO_RECIPIENT_EMAIL_OVERRIDE` | لا | وين يرسل الديمو الإيميلات اللي توافق عليها. الافتراضي: حساب الإرسال نفسه |
| `SILAH_MAX_REQUESTS_PER_MINUTE` | لا | حد الطلبات المشترك للثلاث وكلاء. الافتراضي: 60 |

</div>

```
SILAH_OPENAI_API_KEY=your-openai-api-key-here
```

<div dir="rtl">

> **في Windows:** إذا كان `SILAH_OPENAI_API_KEY` محفوظ كمان في متغيرات البيئة حقت Windows نفسها، النظام بياخذ القيمة اللي هناك بدل اللي في `.env`.

## طريقة الاستخدام

1. شغّل `python demo_full_pipeline.py`.
2. اكتب اسمك (ينسجّل مع كل موافقة)، واسم المنتج ووصفه، وبيانات المرسل، والمدينة (الرياض أو جدة أو الدمام)، وكم شركة تبي (من 1 إلى 5).
3. انتظر حوالي دقيقة لين تخلص الثلاث وكلاء.
4. اقرأ القائمة وحزمة المراجعة: كل شركة مع درجتها، وسبب اختيارها، ومسودتها. الحزمة تنحفظ كمان في `review_package.md`.
5. وافق أو ارفض كل مسودة. في الديمو، الإيميلات اللي توافق عليها تروح لإيميلك أنت (أو `DEMO_RECIPIENT_EMAIL_OVERRIDE`)، **وما تروح أبداً للشركات اللي في البيانات**.

لمراجعة المسودات وإرسالها بشكل منفصل، شوف [docs/architecture.md](docs/architecture.md#sending-a-draft-with-send_outreachpy).

## الاختبارات

المشروع فيه **224 اختبار تلقائي**. كلها تشتغل بدون إنترنت وبدون مفتاح API، وولا واحد منها يرسل إيميل. وتغطي:

- تقييم Agent 2 والفلترة والترتيب والحالات الخاصة.
- الربط بين الثلاث وكلاء، والتأكد إن تشغيل النظام ما يرسل أبداً.
- جودة المدخلات اللي توصل لـ Agent 3، وإنه ما يقول "انرسل" لإيميل ما انرسل.
- نقطة الموافقة وسجل القرارات والفحص التلقائي للمسودات.
- حزمة المراجعة.
- التعامل مع الأخطاء: ملف بيانات ناقص أو خربان، أخطاء الـ API، أخطاء الإرسال.
- حد الطلبات المشترك.

**توزيع الاختبارات:**

| الملف | عدد الاختبارات |
|---|---|
| `test_agent2_scoring.py` | 96 |
| `test_orchestrator.py` | 29 |
| `test_approval.py` | 27 |
| `test_review_package.py` | 24 |
| `test_error_handling.py` | 19 |
| `test_agent3_quality.py` | 17 |
| `test_ratelimit.py` | 12 |
| **المجموع** | **224** |

### تشغيل الاختبارات

</div>

```bash
pytest -q
```

<div dir="rtl">

`test_agent.py` و `test_outreach.py` سكربتات يدوية تتصل بالـ API الحقيقي (`python test_agent.py`)، ومو جزء من الاختبارات التلقائية.

## هيكل المشروع

</div>

```
product_agent.py         # Agent 1: buyer profile and industries
qualification_agent.py   # Agent 2: entry point
scoring.py               # Agent 2: filtering, scoring and ranking
scoring_config.py        # Agent 2: weights, thresholds and model settings
industry_lookup.py       # Agent 2: industry taxonomy and related industries
prospect_loader.py       # loads the company dataset
outreach_agent.py        # Agent 3: drafting emails and sending over SMTP
orchestrator.py          # connects the three agents
approval.py              # approval checkpoint, audit log, draft check
review_package.py        # the review package shown before approval
send_outreach.py         # sends drafts you have already reviewed
ratelimit.py             # rate limit shared by the three agents
database.py              # optional Supabase storage (not used by the pipeline)
demo_full_pipeline.py    # interactive demo: run, review, approve, send
demo_pipeline_run.py     # non-interactive end-to-end run
demo_agent2_run.py       # Agent 2 on its own
diagnose_embeddings.py   # diagnostic for the embedding step
silah_data.csv           # the dataset: 500 companies (constructed, based on ~100 real ones)
test_*.py                # tests
docs/                    # detailed documentation and PDFs
```

<div dir="rtl">

## التوثيق

التوثيق التفصيلي بالإنجليزي:

- [البنية والربط بين الوكلاء](docs/architecture.md): كيف تترابط الوكلاء، والإعدادات، وحد الطلبات، والتعامل مع الأخطاء
- [Agent 1](docs/agent1.md) و [Agent 2](docs/agent2.md) و [Agent 3](docs/agent3.md): كل وكيل بالتفصيل
- [تشغيل الديمو](docs/demo.md)
- [ملخص المشروع](docs/project-brief.md): قرارات التصميم، والمشاكل اللي شكّلت النظام، والأرقام
- [نظرة عامة على المشروع (PDF)](docs/Silah_Project_Overview.pdf) و [بنية النظام (PDF)](docs/system_architecture.pdf)

## حدود المشروع

- البيانات ملف فيه 500 شركة في الرياض وجدة والدمام، وهي بيانات مصنّعة: بنينا تقريباً 100 صف من شركات سعودية حقيقية، والباقي ولّدناه بناءً على هذي الـ 100 صف، عشان نختبر النظام على حجم أكبر. ما فيه بحث مباشر عن شركات جديدة ولا تحديث للبيانات، وبيانات التواصل ما تم التحقق منها.
- وصف كل شركة سطر واحد بس، وهذا يحد من مدى تخصيص الإيميل.
- العلاقات بين القطاعات المستخدمة في المطابقة معمولة يدوياً لهذا التصنيف، وتحتاج توسيع لو تغيّر السوق.
- ما فيه ربط مع أنظمة CRM، ولا متابعة للردود، ولا إيميلات متابعة. النظام يوقف عند أول إيميل.
- الإرسال يشتغل أفضل مع Gmail. Microsoft قاعدة توقف تسجيل الدخول العادي عبر SMTP لحسابات Outlook/Hotmail الشخصية.
- نصوص الشركات والمنتج تنرسل لـ OpenAI API، فلا تستخدمه مع بيانات سرية.

</div>
