// Copyright 2023 Zilliz
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package packed

/*
#cgo pkg-config: milvus_core milvus-storage

#include <stdlib.h>
#include "milvus-storage/ffi_filesystem_c.h"
*/
import "C"

import (
	"context"
	"net/url"
	"strings"
	"unsafe"

	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

// WriteFile writes raw bytes to a file using milvus-storage filesystem FFI.
// filePath is the full storage path (rootPath/basePath/...).
func WriteFile(
	storageConfig *indexpb.StorageConfig,
	filePath string,
	data []byte,
) error {
	cProperties, err := MakePropertiesFromStorageConfig(storageConfig, nil)
	if err != nil {
		return merr.WrapErrStorage(err, "failed to create properties")
	}
	defer C.loon_properties_free(cProperties)

	cPath := C.CString(filePath)
	defer C.free(unsafe.Pointer(cPath))
	pathLen := C.uint32_t(len(filePath))

	// Get filesystem handle (LRU-cached by C++ side)
	var fsHandle C.FileSystemHandle
	result := C.loon_filesystem_get(cProperties, cPath, pathLen, &fsHandle)
	if err := HandleLoonFFIResult(result); err != nil {
		return merr.WrapErrStorage(err, "failed to get filesystem")
	}
	defer C.loon_filesystem_destroy(fsHandle)

	// Local filesystem requires parent directories to exist before writing.
	// Object stores (S3/MinIO/GCS) don't have real directories.
	if storageConfig.GetStorageType() == "local" {
		if idx := strings.LastIndex(filePath, "/"); idx > 0 {
			dir := filePath[:idx]
			cDir := C.CString(dir)
			defer C.free(unsafe.Pointer(cDir))
			acquireManifestFFI(context.Background())
			result = C.loon_filesystem_create_dir(fsHandle, cDir, C.uint32_t(len(dir)), true)
			releaseManifestFFI()
			if err := HandleLoonFFIResult(result); err != nil {
				return merr.WrapErrStorage(err, "failed to create parent directory %q", dir)
			}
		}
	}

	// Write file atomically
	var dataPtr *C.uint8_t
	if len(data) > 0 {
		dataPtr = (*C.uint8_t)(unsafe.Pointer(&data[0]))
	}

	acquireManifestFFI(context.Background())
	defer releaseManifestFFI()
	result = C.loon_filesystem_write_file(
		fsHandle,
		cPath, pathLen,
		dataPtr, C.uint64_t(len(data)),
		nil, 0, // no file metadata
	)
	return HandleLoonFFIResult(result)
}

// deleteFilesWithProperties deletes one or more files sharing the same
// filesystem target using a single LoonProperties handle and reused
// FileSystemHandle. Used for best-effort cleanup of uncommitted artifacts
// such as footer bundle files on transaction failure.
func deleteFilesWithProperties(
	ctx context.Context,
	cProperties *C.LoonProperties,
	fsPath string,
	filePaths []string,
	extfs ExternalSpecContext,
	onErr func(filePath string, err error),
) {
	if cProperties == nil || len(filePaths) == 0 {
		return
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		if onErr != nil {
			onErr(filePaths[0], err)
		}
		return
	}
	if fsPath == "" {
		fsPath = filePaths[0]
	}

	cFSPath := C.CString(fsPath)
	defer C.free(unsafe.Pointer(cFSPath))

	var fsHandle C.FileSystemHandle
	result := C.loon_filesystem_get(cProperties, cFSPath, C.uint32_t(len(fsPath)), &fsHandle)
	if err := HandleLoonFFIResult(result); err != nil {
		if onErr != nil {
			onErr(fsPath, merr.WrapErrStorage(err, "failed to get filesystem for delete"))
		}
		return
	}
	defer C.loon_filesystem_destroy(fsHandle)

	for _, filePath := range filePaths {
		if filePath == "" {
			continue
		}
		if err := ctx.Err(); err != nil {
			if onErr != nil {
				onErr(filePath, err)
			}
			return
		}
		deletePath := filesystemDeletePath(filePath, cProperties, extfs)
		if err := deleteFileWithHandle(ctx, fsHandle, deletePath); err != nil {
			if onErr != nil {
				onErr(filePath, err)
			}
		}
	}
}

func deleteFileWithHandle(ctx context.Context, fsHandle C.FileSystemHandle, deletePath string) error {
	if err := acquireManifestFFI(ctx); err != nil {
		return err
	}
	defer releaseManifestFFI()
	if err := ctx.Err(); err != nil {
		return err
	}
	cPath := C.CString(deletePath)
	defer C.free(unsafe.Pointer(cPath))
	result := C.loon_filesystem_delete_file(fsHandle, cPath, C.uint32_t(len(deletePath)))
	return HandleLoonFFIResult(result)
}

// filesystemDeletePath converts a stored file path or URI into the key/path
// expected by loon_filesystem_delete_file for the filesystem resolved from
// cProperties. Handles local paths, file:// URIs, Milvus scheme://address/bucket/key
// URIs, standard scheme://bucket/key URIs, and extfs-aliased URIs.
func filesystemDeletePath(filePath string, cProperties *C.LoonProperties, extfs ExternalSpecContext) string {
	u, err := url.Parse(filePath)
	if err != nil || u.Scheme == "" {
		return filePath
	}
	if strings.EqualFold(u.Scheme, "file") {
		return u.Path
	}
	trimmed := strings.TrimPrefix(u.Path, "/")
	if extfs.Source != "" && cProperties != nil {
		if resolved, err := externalFilesystemFilePath(filePath, cProperties, extfs); err == nil && resolved != filePath {
			return resolved
		}
		if u.Host == "" {
			extBucket := loonPropertyString(cProperties, ExtfsPrefixForCollection(extfs.CollectionID)+"bucket_name")
			if extBucket != "" && strings.HasPrefix(trimmed, extBucket+"/") {
				return strings.TrimPrefix(trimmed, extBucket+"/")
			}
		}
	}
	if cProperties != nil {
		bucketName := loonPropertyString(cProperties, PropertyFSBucketName)
		address := loonPropertyString(cProperties, PropertyFSAddress)
		if u.Host != "" && bucketName != "" && u.Host == bucketName {
			return trimmed
		}
		if bucketName != "" && strings.HasPrefix(trimmed, bucketName+"/") {
			return strings.TrimPrefix(trimmed, bucketName+"/")
		}
		if address != "" {
			if addrHost, err := propertyAddressHost(address); err == nil && addrHost != "" && u.Host == addrHost {
				if _, key, ok := strings.Cut(trimmed, "/"); ok {
					return key
				}
				return trimmed
			}
		}
	}
	return trimmed
}

// ReadFile reads an entire file using milvus-storage filesystem FFI.
func ReadFile(
	storageConfig *indexpb.StorageConfig,
	filePath string,
) ([]byte, error) {
	return ReadFileWithExternalSpec(storageConfig, filePath, ExternalSpecContext{})
}

// ReadFileWithExternalSpec reads a resolved external path, such as a path from
// an explore result or a Milvus manifest, using external_spec.extfs aliases.
// Raw source snapshot paths are handled by the source metadata entry points.
func ReadFileWithExternalSpec(
	storageConfig *indexpb.StorageConfig,
	filePath string,
	extfs ExternalSpecContext,
) ([]byte, error) {
	return readFileWithExternalSpec(storageConfig, filePath, extfs, externalPathResolved)
}

// readExternalSourceFile interprets a raw source metadata path before reading it.
// Keep this distinction at source ingestion, not at downstream storage readers.
func readExternalSourceFile(
	storageConfig *indexpb.StorageConfig,
	filePath string,
	extfs ExternalSpecContext,
) ([]byte, error) {
	return readFileWithExternalSpec(storageConfig, filePath, extfs, externalPathSource)
}

func readFileWithExternalSpec(
	storageConfig *indexpb.StorageConfig,
	filePath string,
	extfs ExternalSpecContext,
	pathForm externalPathForm,
) ([]byte, error) {
	cProperties, err := MakePropertiesFromStorageConfig(storageConfig, nil)
	if err != nil {
		return nil, merr.Wrap(err, "failed to create properties")
	}
	defer C.loon_properties_free(cProperties)
	if err := injectExternalSpecProperties(cProperties, extfs.CollectionID, extfs.Source, extfs.Spec); err != nil {
		return nil, merr.Wrap(err, "inject extfs")
	}

	filesystemPath, normalizedFilePath, err := normalizeExternalPathForFilesystemForm(filePath, cProperties, extfs, pathForm)
	if err != nil {
		return nil, merr.WrapErrServiceInternalErr(err, "normalize external file path")
	}
	cPath := C.CString(normalizedFilePath)
	defer C.free(unsafe.Pointer(cPath))
	pathLen := C.uint32_t(len(normalizedFilePath))

	var fsHandle C.FileSystemHandle
	cFilesystemPath := C.CString(filesystemPath)
	defer C.free(unsafe.Pointer(cFilesystemPath))
	result := C.loon_filesystem_get(cProperties, cFilesystemPath, C.uint32_t(len(filesystemPath)), &fsHandle)
	if err := HandleLoonFFIResult(result); err != nil {
		return nil, merr.Wrap(err, "failed to get filesystem")
	}
	defer C.loon_filesystem_destroy(fsHandle)

	var outData *C.uint8_t
	var outSize C.uint64_t
	acquireManifestFFI(context.Background())
	defer releaseManifestFFI()
	result = C.loon_filesystem_read_file_all(fsHandle, cPath, pathLen, &outData, &outSize)
	if err := HandleLoonFFIResult(result); err != nil {
		return nil, merr.Wrapf(err, "read file %s via filesystem %s", normalizedFilePath, filesystemPath)
	}
	if outData == nil || outSize == 0 {
		return nil, nil
	}
	defer C.free(unsafe.Pointer(outData))
	return C.GoBytes(unsafe.Pointer(outData), C.int(outSize)), nil
}

func normalizeExternalResolvedPathForFilesystem(path string, properties *C.LoonProperties, extfs ExternalSpecContext) (string, string, error) {
	return normalizeExternalPathForFilesystemForm(path, properties, extfs, externalPathResolved)
}

func normalizeExternalPathForFilesystemForm(
	path string,
	properties *C.LoonProperties,
	extfs ExternalSpecContext,
	pathForm externalPathForm,
) (string, string, error) {
	if extfs.Source == "" || path == "" || properties == nil {
		return path, path, nil
	}

	filesystemPath, err := resolveExternalRelativePath(path, properties, extfs, pathForm)
	if err != nil {
		return "", "", err
	}

	filePath, err := externalFilesystemFilePath(filesystemPath, properties, extfs)
	if err != nil {
		return "", "", err
	}
	return filesystemPath, filePath, nil
}

func externalFilesystemFilePath(path string, properties *C.LoonProperties, extfs ExternalSpecContext) (string, error) {
	u, err := url.Parse(path)
	if err != nil {
		return "", err
	}
	if u.Scheme == "" || u.Host == "" {
		return path, nil
	}

	prefix := ExtfsPrefixForCollection(extfs.CollectionID)
	address := loonPropertyString(properties, prefix+"address")
	bucketName := loonPropertyString(properties, prefix+"bucket_name")
	if address == "" || bucketName == "" {
		return path, nil
	}

	addressHost, err := propertyAddressHost(address)
	if err != nil {
		return "", err
	}
	if addressHost != "" && addressHost != u.Host {
		return path, nil
	}

	key := strings.TrimPrefix(u.Path, "/")
	if key == "" {
		return key, nil
	}
	if key == bucketName {
		return "", nil
	}
	if strings.HasPrefix(key, bucketName+"/") {
		return strings.TrimPrefix(key, bucketName+"/"), nil
	}
	if u.Host == bucketName {
		return key, nil
	}
	return path, nil
}
