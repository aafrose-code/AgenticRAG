# for vector store ingestion
import gc
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader
from playwright.sync_api import sync_playwright

load_dotenv()

RAW_DIR = Path("data/raw")
PARSED_DIR = Path("data/parsed")
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "rag-chroma"
INDEX_BATCH_SIZE = 100
TEXT_SUFFIXES = {".h", ".c", ".hpp", ".txt", ".md"}
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
}

product_urls = [
    "https://www.st.com/en/microcontrollers-microprocessors/stm32f407-417.html",
    "https://www.st.com/en/microcontrollers-microprocessors/stm32f407vg.html",
    "https://www.st.com/en/evaluation-tools/stm32f4discovery.html",
]
technical_documentation_urls = [
    "https://www.st.com/resource/en/datasheet/stm32f407vg.pdf",
    "https://www.st.com/resource/en/datasheet/stm32f407vg.pdf",
    "https://www.st.com/resource/en/reference_manual/DM00031020.pdf",
    "https://www.st.com/resource/en/programming_manual/dm00046982-stm32-cortex-m4-mcus-and-mpus-programming-manual-stmicroelectronics.pdf",
    "https://www.st.com/resource/en/errata_sheet/es0182-stm32f405407xx-and-stm32f415417xx-device-limitations-stmicroelectronics.pdf",
]
peripheral_and_firmware_application_notesurls = [
    "https://www.st.com/resource/en/application_note/an4031-using-the-stm32-direct-memory-access-controller-dmac-stmicroelectronics.pdf",
    "https://www.st.com/resource/en/application_note/dm00042534-timers-and-pwm-generation-using-stm32-microcontrollers-stmicroelectronics.pdf",
    "https://www.st.com/resource/en/application_note/an4776-using-the-stm32-dma-controller-stmicroelectronics.pdf",
    "https://www.st.com/resource/en/application_note/cd00211314-how-to-optimize-the-adc-accuracy-in-the-stm32-mcus-stmicroelectronics.pdf",
    "https://www.st.com/resource/en/application_note/an4899-guidelines-for-gpio-hardware-settings-and-lowpower-consumption-on-stm32-mcus-stmicroelectronics.pdf",
    "https://www.st.com/resource/en/application_note/DM00036052-.pdf",
    "https://www.st.com/resource/en/application_note/an4879-usb-hardware-design-guidelines-for-stm32-microcontrollers-stmicroelectronics.pdf",
    "https://www.st.com/resource/en/application_note/dm00036065-eeprom-emulation-in-stm32f40x-stm32f41x-microcontrollers-stmicroelectronics.pdf",
]
firmware_updates_urls = [
    "https://www.st.com/resource/en/application_note/an2606-stm32-microcontroller-system-memory-boot-mode-an2606-stmicroelectronics.pdf",
    "https://www.st.com/resource/en/application_note/an3155-how-to-use-usart-protocol-in-bootloader-on-stm32-mcus-stmicroelectronics.pdf",
    "https://www.st.com/resource/en/application_note/an3965-stm32f40xstm32f41x-inapplication-programming-using-the-usart-stmicroelectronics.pdf",
    "https://www.st.com/resource/en/application_note/dm00272912-managing-memory-protection-unit-in-stm32-mcus-stmicroelectronics.pdf",
]
hardware_and_electrical_design_urls = [
    "https://www.st.com/resource/en/application_note/dm00115714-getting-started-with-stm32f4xxxx-mcu-hardware-development-stmicroelectronics.pdf",
    "https://www.st.com/resource/en/application_note/cd00221665-oscillator-design-guide-for-stm8afals-stm32-mcus-and-mpus-stmicroelectronics.pdf",
    "https://www.st.com/resource/en/application_note/an1709-emc-design-guide-for-st-microcontrollers-stmicroelectronics.pdf",
    "https://www.st.com/resource/en/user_manual/um1472-stm32f4-discovery-stmicroelectronics.pdf",
    "https://www.st.com/resource/en/schematic_pack/mb997-f407vgt6-e01_schematic.pdf",
]
firmware_libraries_urls = [
    "https://www.st.com/en/embedded-software/stm32cubef4.html",
    "https://github.com/STMicroelectronics/STM32CubeF4",
    "https://github.com/STMicroelectronics/stm32f4xx-hal-driver",
    "https://www.st.com/resource/en/user_manual/dm00105879-stm32cube-hal-and-lowlayer-drivers-api-reference-manual-stmicroelectronics.pdf",
    "https://github.com/STMicroelectronics/cmsis-device-f4",
    "https://github.com/STMicroelectronics/cmsis-device-f4/blob/master/Include/stm32f407xx.h",
    "https://arm-software.github.io/CMSIS_6/latest/Core/index.html",
]
development_and_debugging_urls = [
    "https://www.st.com/en/development-tools/stm32cubemx.html",
    "https://www.st.com/en/development-tools/stm32cubeide.html",
    "https://www.st.com/en/development-tools/stm32cubeprog.html",
    "https://www.st.com/en/embedded-software/x-cube-mcsdk.html",
]


def all_urls() -> list[str]:
    urls = (
        product_urls
        + technical_documentation_urls
        + peripheral_and_firmware_application_notesurls
        + firmware_updates_urls
        + hardware_and_electrical_design_urls
        + firmware_libraries_urls
        + development_and_debugging_urls
    )
    return list(dict.fromkeys(urls))


def is_st_html(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.netloc.endswith("st.com") and not parsed.path.lower().endswith(".pdf")


def local_path_for(url: str) -> Path:
    parsed = urlparse(url)
    name = Path(parsed.path).name or "index.html"
    if not Path(name).suffix:
        name = f"{name}.html"
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    return RAW_DIR / f"{digest}_{name}"


def download_url_for(url: str) -> str:
    parsed = urlparse(url)
    if parsed.netloc == "github.com" and "/blob/" in parsed.path:
        raw_path = parsed.path.replace("/blob/", "/", 1)
        return f"https://raw.githubusercontent.com{raw_path}"
    return url


def looks_like_html(path: Path) -> bool:
    head = path.read_bytes()[:256].lstrip().lower()
    return head.startswith(b"<!doctype html") or head.startswith(b"<html")


def download_with_requests(url: str, dest: Path) -> None:
    with requests.get(
        download_url_for(url), headers=REQUEST_HEADERS, timeout=120, stream=True
    ) as response:
        response.raise_for_status()
        dest.write_bytes(response.content)


def download_st_html_pages(urls: list[str]) -> None:
    pending = [url for url in urls if not local_path_for(url).exists()]
    if not pending:
        return

    with sync_playwright() as playwright:
        # Headless Chromium is reset by ST.com; Firefox can load the same pages.
        browser = playwright.firefox.launch(headless=True)
        page = browser.new_page(user_agent=REQUEST_HEADERS["User-Agent"])
        for url in pending:
            dest = local_path_for(url)
            last_error = None
            for attempt in range(1, 4):
                try:
                    print(f"Fetching ST page with browser: {url} (attempt {attempt})")
                    page.goto(url, wait_until="domcontentloaded", timeout=60000)
                    dest.write_text(page.content(), encoding="utf-8")
                    last_error = None
                    break
                except Exception as error:
                    last_error = error
                    print(f"ST page fetch failed: {error}")
                    page.close()
                    time.sleep(3 * attempt)
                    page = browser.new_page(user_agent=REQUEST_HEADERS["User-Agent"])
            if last_error is not None:
                print(f"Skipping ST page after retries: {url}")
            time.sleep(2)
        browser.close()


def download_documents(urls: list[str]) -> list[Path]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    local_files: list[Path] = []
    st_html_urls = [url for url in urls if is_st_html(url)]
    other_urls = [url for url in urls if not is_st_html(url)]

    for url in other_urls:
        dest = local_path_for(url)
        needs_download = not dest.exists()
        if dest.exists() and "github.com" in url and "/blob/" in url and looks_like_html(dest):
            needs_download = True
        if needs_download:
            print(f"Downloading: {url}")
            download_with_requests(url, dest)
        else:
            print(f"Already downloaded: {dest.name}")
        local_files.append(dest)

    download_st_html_pages(st_html_urls)
    for url in st_html_urls:
        path = local_path_for(url)
        if path.exists():
            local_files.append(path)
    return local_files


def parser_path_for(path: Path) -> Path:
    suffix = path.suffix.lower()
    if looks_like_html(path) and suffix not in {".html", ".htm"}:
        alias = path.with_name(path.name + ".html")
        if not alias.exists():
            alias.write_bytes(path.read_bytes())
        return alias
    if suffix in TEXT_SUFFIXES:
        alias = path.with_name(path.name + ".txt")
        if not alias.exists():
            alias.write_bytes(path.read_bytes())
        return alias
    return path


def cache_path_for(path: Path) -> Path:
    return PARSED_DIR / f"{path.name}.json"


def load_cached_documents(path: Path) -> list[Document] | None:
    cache_path = cache_path_for(path)
    if not cache_path.exists():
        return None
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    return [
        Document(page_content=item["page_content"], metadata=item["metadata"])
        for item in payload
    ]


def save_cached_documents(path: Path, docs: list[Document]) -> None:
    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    payload = [
        {"page_content": doc.page_content, "metadata": doc.metadata} for doc in docs
    ]
    cache_path_for(path).write_text(json.dumps(payload), encoding="utf-8")


def load_local_document(path: Path) -> list[Document]:
    cached = load_cached_documents(path)
    if cached is not None:
        print(f"Using cached parse: {path.name}")
        return cached

    parse_path = parser_path_for(path)
    print(f"Parsing: {path.name}")
    try:
        parsed_docs = UnstructuredLoader(
            file_path=str(parse_path),
            strategy="fast",
            chunking_strategy="basic",
            max_characters=1000000,
        ).load()
    except Exception as error:
        print(f"Skipping {path.name}: {error}")
        return []
    save_cached_documents(path, parsed_docs)
    return parsed_docs


def load_local_documents(paths: list[Path]):
    docs = []
    for path in paths:
        docs.extend(load_local_document(path))
    return docs


def get_vectorstore() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OpenAIEmbeddings(),
        persist_directory=CHROMA_DIR,
    )


class _LazyRetriever:
    def invoke(self, *args, **kwargs):
        return get_vectorstore().as_retriever().invoke(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(get_vectorstore().as_retriever(), name)


retriever = _LazyRetriever()


def reset_chroma_dir() -> None:
    chroma_path = Path(CHROMA_DIR)
    if chroma_path.exists():
        shutil.rmtree(chroma_path)


def ingest() -> None:
    urls = all_urls()
    local_files = download_documents(urls)
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=800, chunk_overlap=80
    )

    reset_chroma_dir()
    vectorstore = get_vectorstore()
    indexed = 0

    for path in local_files:
        docs = load_local_document(path)
        chunks = text_splitter.split_documents(docs)
        del docs
        for chunk in chunks:
            chunk.metadata.pop("orig_elements", None)

        for start in range(0, len(chunks), INDEX_BATCH_SIZE):
            batch = chunks[start : start + INDEX_BATCH_SIZE]
            vectorstore.add_documents(batch)
            indexed += len(batch)
            print(f"Indexed {indexed} chunks")
            gc.collect()

        del chunks
        gc.collect()

    print(f"Ingestion complete: {indexed} chunks in {CHROMA_DIR}")


if __name__ == "__main__":
    ingest()
