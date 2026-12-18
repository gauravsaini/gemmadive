import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
  id("com.android.application")
}

android {
  namespace = "com.gemmadive.app"
  compileSdk = 35

  // F-Droid / open-source APK hygiene: omit Play dependency metadata block from signed APK.
  dependenciesInfo {
    includeInApk = false
    includeInBundle = false
  }

  defaultConfig {
    applicationId = "com.gemmadive.app"
    minSdk = 30
    targetSdk = 34
    versionCode = 41
    versionName = "1.1.1"
  }

  buildTypes {
    release {
      isMinifyEnabled = false
    }
  }
  compileOptions {
    sourceCompatibility = JavaVersion.VERSION_17
    targetCompatibility = JavaVersion.VERSION_17
  }
  packaging {
    jniLibs {
      pickFirsts += "**/liblitertlm_jni.so"
    }
  }
}

dependencies {
  implementation("androidx.core:core-ktx:1.15.0")
  implementation("androidx.activity:activity-ktx:1.9.3")
  implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
  implementation("com.google.ai.edge.litertlm:litertlm-android:0.20.1")
  testImplementation("junit:junit:4.13.2")
}

kotlin {
  compilerOptions {
    jvmTarget.set(JvmTarget.JVM_17)
  }
}
