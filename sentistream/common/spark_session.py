"""Création de la SparkSession + correction de l'environnement Windows.

Sur ce poste :
- JAVA_HOME pointe vers un JDK supprimé -> on cherche un JDK 17+ valide ;
- SPARK_HOME pointe vers Spark 3.5.8 alors que la librairie Python est PySpark 4.x
  -> on l'ignore pour utiliser le Spark embarqué dans PySpark ;
- Hadoop a besoin de winutils.exe + hadoop.dll : on utilise <projet>/hadoop/bin
  s'il existe, sinon HADOOP_HOME.
"""
import glob
import os
import sys

from pyspark.sql import SparkSession

from sentistream.common.paths import PROJECT_ROOT


def _java_major(home: str) -> int:
    """Version majeure du JDK lue dans <home>/release (0 si introuvable)."""
    try:
        with open(os.path.join(home, "release"), encoding="utf-8") as f:
            for line in f:
                if line.startswith("JAVA_VERSION="):
                    v = line.split("=", 1)[1].strip().strip('"')
                    return int(v.split(".")[1] if v.startswith("1.") else v.split(".")[0])
    except (OSError, ValueError, IndexError):
        pass
    return 0


def _fix_java_home():
    """PySpark 4 exige Java 17+. Si JAVA_HOME est absent, cassé ou trop ancien (ex. jdk8 pour
    un autre cours), on choisit un JDK 17+ installé, pour ce processus uniquement."""
    import pyspark
    needed = 17 if int(pyspark.__version__.split(".")[0]) >= 4 else 8
    jh = os.environ.get("JAVA_HOME")
    if jh and os.path.exists(os.path.join(jh, "bin", "java.exe")) and _java_major(jh) >= needed:
        return
    candidates = glob.glob(r"C:\Program Files\Eclipse Adoptium\jdk-*") + \
        glob.glob(r"C:\Program Files\Java\jdk-*")
    candidates = sorted((c for c in candidates if _java_major(c) >= needed), key=_java_major)
    if candidates:
        os.environ["JAVA_HOME"] = candidates[0]   # la plus ancienne compatible (17 avant 21)
        # sinon spark-submit peut trouver un autre java via le PATH
        os.environ["PATH"] = os.path.join(candidates[0], "bin") + os.pathsep + os.environ.get("PATH", "")


def _fix_spark_home():
    sh = os.environ.get("SPARK_HOME")
    if sh:
        import pyspark
        same_version = glob.glob(os.path.join(sh, "jars", f"spark-core_*-{pyspark.__version__}.jar"))
        if not same_version:
            os.environ.pop("SPARK_HOME")


def _fix_hadoop_home():
    local = os.path.join(PROJECT_ROOT, "hadoop")
    if os.path.exists(os.path.join(local, "bin", "winutils.exe")):
        os.environ["HADOOP_HOME"] = local
    hh = os.environ.get("HADOOP_HOME")
    if hh:
        os.environ["PATH"] = os.path.join(hh, "bin") + os.pathsep + os.environ.get("PATH", "")


def _ui_port() -> str:
    """Port de l'interface web Spark. Sous Windows, Hyper-V (Docker Desktop, WSL) réserve souvent
    la plage 3995-4094 : le port 4040 et ses 16 voisins sont alors refusés et Spark ne démarre pas.
    On garde 4040 s'il est libre, sinon on demande un port libre au système."""
    import socket
    for port in (4040, 0):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("0.0.0.0", port))
                return str(sock.getsockname()[1])
        except OSError:
            continue
    return "4040"


def get_spark(app_name: str = "SentiStream", extra_conf: dict | None = None) -> SparkSession:
    if os.name == "nt":
        # la console Windows (cp1252) plante sur les emojis affichés par df.show()
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        _fix_java_home()
        _fix_spark_home()
        _fix_hadoop_home()
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    builder = (SparkSession.builder
               .master(os.environ.get("SPARK_MASTER", "local[*]"))
               .appName(app_name)
               .config("spark.sql.shuffle.partitions", "8")
               .config("spark.sql.session.timeZone", "UTC")
               .config("spark.ui.port", os.environ.get("SPARK_UI_PORT") or _ui_port())
               .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "2g")))
    for k, v in (extra_conf or {}).items():
        builder = builder.config(k, v)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
